"""The site's feed of new VERIFIED units and its ``llms.txt``, beside the sitemap (#3285, #6666).

The feed comes from the records, never the clock. So an unchanged registry rebuilds it byte
for byte, and the deploy uploads (and purges) nothing. ``labinacan.site.feeds`` writes
the sitemap and ``robots.txt`` (#6628).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC
from xml.sax.saxutils import escape

from labinacan.site.feeds import write_site_files

from openinterpretability.builder.pages.llms_txt import write_llms_txt
from openinterpretability.builder.registry.experiment import Experiment

FEED_ENTRIES = 50


def _when(experiment: Experiment) -> str:
    """The verdict's time, in the form that Atom takes.

    Args:
        experiment: Experiment whose verdict timestamp formats as UTC ISO 8601.
    """
    return experiment.record.verdict.timestamp.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def feed(experiments: Sequence[Experiment], site_url: str, site_title: str) -> str:
    """An Atom feed of the newest VERIFIED experiments that no erratum sets aside.

    Args:
        experiments: All built site experiments to filter and sort.
        site_url: Base public URL of the site, with a trailing slash.
        site_title: Site title used as the feed title prefix.

    Returns:
        Atom XML feed string listing up to :data:`FEED_ENTRIES` newest VERIFIED entries.

    Examples:
        >>> xml = feed([], "https://example.org/", "Site")
        >>> "<updated>1970-01-01T00:00:00Z</updated>" in xml
        True
    """
    verified = [e for e in experiments if e.record.verdict.status == "VERIFIED" and not e.set_aside]
    newest = sorted(verified, key=lambda e: (_when(e), e.href), reverse=True)[:FEED_ENTRIES]
    entries = []
    for e in newest:
        url = escape(site_url + e.href)
        slug = escape(e.record.submission.identifier.slug)
        entries.append(
            f"  <entry>\n    <title>{slug} VERIFIED</title>\n"
            f'    <link href="{url}"/>\n    <id>{url}</id>\n'
            f"    <updated>{_when(e)}</updated>\n"
            f"    <summary>{escape(e.record.submission.natural_language_explanation)}</summary>\n"
            "  </entry>\n"
        )
    # Fixed epoch keeps an empty feed reproducible without reading the wall clock.
    updated = _when(newest[0]) if newest else "1970-01-01T00:00:00Z"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<feed xmlns="http://www.w3.org/2005/Atom">\n'
        f"  <title>{escape(site_title)}: new VERIFIED units</title>\n"
        f'  <link href="{escape(site_url)}"/>\n'
        f'  <link rel="self" href="{escape(site_url)}feed.xml"/>\n'
        f"  <id>{escape(site_url)}feed.xml</id>\n"
        f"  <updated>{updated}</updated>\n"
        f"{''.join(entries)}</feed>\n"
    )


def write_feeds(
    report, experiments: Sequence[Experiment], common: dict, model_rows: Sequence[dict] = ()
) -> None:
    """Write ``sitemap.xml``, ``feed.xml``, ``robots.txt`` and ``llms.txt`` in the output dir.

    ``model_rows`` are the Models page's rows, which give ``llms.txt`` its models (#6666).

    Args:
        report: Build report holding the output directory and rendered page list.
        experiments: Site experiments used to generate ``feed.xml``.
        common: Shared site context dictionary with ``site_url`` and ``site_title``.
        model_rows: Summary rows from the Models page for ``llms.txt``.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from types import SimpleNamespace
        >>> common = {
        ...     "site_url": "https://example.org/", "site_title": "Site",
        ...     "description": "a lab.", "repo_url": "https://github.com/o/r",
        ... }
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     report = SimpleNamespace(output_dir=Path(tmp), pages=[])
        ...     write_feeds(report, [], common)
        ...     sorted(p.name for p in Path(tmp).iterdir())
        ['feed.xml', 'llms.txt', 'robots.txt', 'sitemap.xml']
    """
    out, url = report.output_dir, common["site_url"]
    write_site_files(out, report.pages, url)
    (out / "feed.xml").write_bytes(feed(experiments, url, common["site_title"]).encode())
    write_llms_txt(out, common, model_rows)  # after feed.xml, which it lists
