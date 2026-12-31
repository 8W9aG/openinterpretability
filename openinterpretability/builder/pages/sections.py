"""Pages outside the model tree that every build writes: About, Changelog, Research and Posts."""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Iterable, Iterator
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from importlib.metadata import metadata
from pathlib import Path

from labinacan.site import paper_pdf
from labinacan.site.brand import write_brand
from labinacan.site.sections import render_sections

from openinterpretability import DISTRIBUTION
from openinterpretability.builder.pages.explanation_pages import render_explanations
from openinterpretability.builder.pages.fix_pages import render_fixes
from openinterpretability.builder.pages.taxonomy_view import taxonomy_rows
from openinterpretability.core.licenses import DATA_TERMS
from openinterpretability.core.runtime.cache_dirs import cache_root
from openinterpretability.core.schemas import ReviewPolicy
from openinterpretability.record_schema import copy_schemas


def with_explanations(stats: dict, explanations) -> dict:
    """``stats`` with the home page's explanation count: one per prompt page (#4574).

    The count reads the same prompt views that :func:`render_explanations` writes, so the
    tile and the Explanations index agree. A second run on a prompt updates its page, so it
    doesn't count again.

    Args:
        stats: The registry stats mapping whose ``totals`` dict receives the count.
        explanations: The prompt views written to the Explanations index, or None.

    Returns:
        The updated ``stats`` mapping with ``stats["totals"]["explanations"]`` set.

    Examples:
        >>> with_explanations({"totals": {}}, ["p1", "p2"])
        {'totals': {'explanations': 2}}
    """
    stats["totals"]["explanations"] = len(list(explanations or ()))
    return stats


def stats_for_pages(render, stats: dict, explanations, fixes=()) -> dict:
    """``stats`` for the pages: the explanations' and fixes' tiles, and each model's baseline.

    A model's page shows its own learned-basis baseline, so ``render.common`` gets the
    baselines by model name.

    Args:
        render: The site's renderer, whose ``common`` context every page gets.
        stats: The registry's stats (``registry_stats``).
        explanations: The explanations' prompt views.
        fixes: The fix views, one for each fix (#13526).

    Returns:
        ``stats``, with the explanation and fix counts.

    Examples:
        >>> from types import SimpleNamespace
        >>> render = SimpleNamespace(common={})
        >>> found = stats_for_pages(render, {"totals": {}, "baseline": []}, [1, 2], [3])
        >>> found["totals"]["explanations"], found["totals"]["fixes"], render.common["baselines"]
        (2, 1, {})
    """
    render.common["baselines"] = {b.model_name: b for b in stats["baseline"]}
    stats["totals"]["fixes"] = len(list(fixes or ()))
    return with_explanations(stats, explanations)


@contextmanager
def pdf_cache_in_project_folder() -> Iterator[None]:
    """Keep the paper PDFs in this project's cache folder while the block runs (#13791).

    labinacan keeps each paper's PDF in ``~/.cache/<command>/paper-pdf`` (labinacan 0.1.25).
    The command is ``open-interpretability``, but the deploy restores and saves the folder
    that ``make -s cache-dir`` prints (``legacy_names.cache_base``). So in the block,
    ``$OPENINTERPRETABILITY_PDF_CACHE`` names ``<cache folder>/paper-pdf``. A value that is
    set already, such as ``off``, stays. After the block, the variable is removed again.

    Yields:
        None, once, while the variable names the folder.

    Examples:
        >>> name = paper_pdf.PDF_CACHE_ENV
        >>> was = os.environ.pop(name, None)
        >>> with pdf_cache_in_project_folder():
        ...     paper_pdf.cache_dir() == cache_root(name, "paper-pdf")
        True
        >>> name in os.environ
        False
        >>> if was is not None:
        ...     os.environ[name] = was
    """
    name = paper_pdf.PDF_CACHE_ENV
    if name in os.environ:
        yield
        return
    os.environ[name] = str(cache_root(name, paper_pdf.PDF_CACHE_NAME))
    try:
        yield
    finally:
        del os.environ[name]


def render_reference_pages(
    render,
    papers_dir: Path | None,
    report,
    pdfs: bool = False,
    explanations=(),
    posts_dir: Path | None = None,
    unit_pages: AbstractSet[str] | None = None,
    fixes=(),
) -> None:
    """Write About, Changelog, Research, its literature review, explanations, fixes and Posts.

    labinacan writes the sections that any project has (:func:`render_sections`). This
    repo adds About, with the brand's images, the explanations (#6628) and the fixes
    (#13182).

    Args:
        render: The site's renderer.
        papers_dir: The folder of the papers, or None for an empty Research section.
        report: The build's report, which collects the pages written.
        pdfs: Print each paper's PDF.
        explanations: The
            :class:`~openinterpretability.builder.pages.explanation_pages.ExplanationView` of
            each prompt.
        posts_dir: The folder of the posts, or None for an empty Posts section (#4650).
        unit_pages: The unit pages that the build writes, so that an explanation or an
            answer links only those (#5727). None links every unit.
        fixes: The :class:`~openinterpretability.builder.pages.fix_pages.FixView` of each fix.
    """
    views, fix_views = list(explanations), list(fixes)

    def about(render) -> None:
        """Write About, the page for a missing path, the record schemas, and the brand files.

        Args:
            render: The site's renderer.
        """
        license = metadata(DISTRIBUTION)["License-Expression"]
        taxonomy = taxonomy_rows(render.common["repo_url"])
        render("about.html", "about.html", policy=ReviewPolicy(), license=license,
               taxonomy=taxonomy, **DATA_TERMS)  # fmt: skip
        render("404.html", "404.html")  # the host serves it for a path with no page (#3286)
        report.pages.extend(copy_schemas(render.output_dir))  # each protocol's (#3291)
        report.pages.extend(write_brand(render.output_dir))

    def explained(render) -> None:
        """Write the explanations' pages.

        Args:
            render: The site's renderer.
        """
        render_explanations(render, views, unit_pages)

    def fixed(render) -> None:
        """Write the fixes' pages.

        Args:
            render: The site's renderer.
        """
        render_fixes(render, fix_views)

    # The Research index links the explanations and the fixes when there are any.
    index = {"explained": bool(views), "fixed": bool(fix_views)}
    with pdf_cache_in_project_folder():
        render_sections(render, report, (about, explained, fixed), papers_dir=papers_dir,
                        posts_dir=posts_dir, pdfs=pdfs, research_index=index)  # fmt: skip
    fix_readme_links(render.output_dir, report.pages, render.common["repo_url"])


_HREF = re.compile(r'href="([^"]+)"')
_SECTIONS = ("research", "posts")
_INDEX_SUFFIX = "/index.html"


def _rewrite_readme_hrefs(html: str, page_rel: str, output_dir: Path, repo_url: str) -> str:
    """Point unbuilt non-section ``index.html`` links in ``html`` at ``README.md`` on GitHub.

    ``labinacan.site.research._rewrite_links`` turns every relative ``README.md`` link into
    ``index.html``. A link that leaves ``research/`` or ``posts/`` for a folder with no built
    page (such as ``docs/codebook/README.md``) then breaks (#8674).

    Args:
        html: The rendered HTML of one paper or post page.
        page_rel: The page's POSIX path under ``output_dir``.
        output_dir: The site's output folder.
        repo_url: The repository's URL, with no trailing slash.

    Returns:
        ``html`` with each unbuilt link rewritten to ``{repo_url}/blob/main/.../README.md``.
    """
    folder = posixpath.dirname(page_rel)
    section = page_rel.split("/")[0] + "/"

    def replace(match: re.Match[str]) -> str:
        """Rewrite one ``href`` attribute when it names an unbuilt repository README.

        Args:
            match: One ``href="..."`` match from :data:`_HREF`.

        Returns:
            The rewritten ``href="..."`` attribute, or the original match.
        """
        href = match.group(1)
        if not href.endswith(_INDEX_SUFFIX) or href.startswith("/") or ":" in href:
            return match.group(0)
        resolved = posixpath.normpath(posixpath.join(folder, href))
        # Leave broken sibling-paper and site-escaping links alone so link checks catch them.
        if resolved.startswith("../") or resolved.startswith(section):
            return match.group(0)
        if (output_dir / resolved).exists():
            return match.group(0)
        readme = resolved[: -len("index.html")] + "README.md"
        return f'href="{repo_url}/blob/main/{readme}"'

    return _HREF.sub(replace, html)


def fix_readme_links(output_dir: Path, pages: Iterable[object], repo_url: str) -> int:
    """Rewrite unbuilt repository ``README.md`` links in rendered papers and posts (#8674).

    Args:
        output_dir: The site's output folder.
        pages: The paths collected in the build report. Skip any entry that is not a ``Path``.
        repo_url: The repository's URL, with no trailing slash.

    Returns:
        The number of pages whose HTML changed.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = Path(tmp)
        ...     page = out / "research" / "p" / "index.html"
        ...     page.parent.mkdir(parents=True)
        ...     _ = page.write_text('<a href="../../docs/codebook/index.html">cb</a>')
        ...     fix_readme_links(out, [page], "https://example.org/repo")
        1
    """
    changed = 0
    for page in pages:
        if not isinstance(page, Path):
            continue
        rel = page.relative_to(output_dir)
        if len(rel.parts) < 3 or rel.parts[0] not in _SECTIONS or rel.name != "index.html":
            continue
        html = page.read_text()
        updated = _rewrite_readme_hrefs(html, rel.as_posix(), output_dir, repo_url)
        if updated != html:
            page.write_text(updated)
            changed += 1
    return changed
