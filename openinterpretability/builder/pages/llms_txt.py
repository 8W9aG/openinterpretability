"""The site's ``/llms.txt``: a short map of the site for language models (llmstxt.org, #6666).

The site has thousands of unit and experiment pages. This file names the few pages that
matter: the project, the protocol, each model, each paper, the literature review and the
data. Each line comes from data that the build has. The papers come from the Research
section's feeds, which labinacan writes earlier in the same build. So the file cannot go
stale, and an unchanged registry rebuilds it byte for byte.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

from labinacan.site.research_feeds import LITERATURE_FEED, PAPERS_FEED, PUBLISHED_FEED

from openinterpretability.builder.export.parquet_export import LATEST

LLMS_TXT = "llms.txt"
ATOM = "{http://www.w3.org/2005/Atom}"
# The end of a sentence: a full stop, a question or an exclamation, then a space and a capital.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

# The site's own pages that the Project section lists, with a note for each. A page that
# the build did not write is left out.
PROJECT_PAGES = (
    ("Registry", "index.html", "the home page: totals, the newest verdicts and each model"),
    ("About", "about.html", "what the project is, how a claim is tested, and the licence"),
    ("Models", "models/index.html", "each model, its size, and its VERIFIED units"),
)
# The repository's documents that the Project section lists. The site has no page for them.
REPO_DOCS = (
    ("Protocol", "docs/PROTOCOL.md", "the rules that decide each verdict"),
    ("Research questions", "docs/research-questions.md", "the open questions of the project"),
)
# The literature review and the data downloads, each listed when the build wrote it.
DATA_FILES = (
    ("Literature review", "research/literature/index.html",
     "one page for each paper or post that the project reviewed"),
    ("Literature feed", LITERATURE_FEED, "an Atom feed of the literature reviews"),
    ("Registry data", LATEST, "every experiment in one Parquet file"),
    ("Data manifest", "data/manifest.json", "the Parquet file's snapshot, digest and date"),
    ("Feed of VERIFIED units", "feed.xml", "an Atom feed of the newest VERIFIED units"),
    ("Papers feed", PAPERS_FEED, "an Atom feed of the papers"),
)  # fmt: skip


def first_sentence(text: str) -> str:
    """Return the first sentence of ``text``, or all of ``text`` when it has one sentence.

    Each run of white space becomes one space, so a line of ``llms.txt`` stays one line.

    Args:
        text: A paper's abstract, or any text.

    Returns:
        The first sentence.

    Examples:
        >>> first_sentence("We ask a question. Then we answer it.")
        'We ask a question.'
        >>> first_sentence("One  sentence   only.")
        'One sentence only.'
    """
    return _SENTENCE_END.split(" ".join(text.split()))[0]


def _entries(path: Path) -> list[tuple[str, str, str, str]]:
    """Return the (title, link, summary, updated) of each entry of an Atom feed, in order.

    labinacan's feeds give each entry all four, so they have no default.

    Args:
        path: The feed's file.

    Returns:
        The entries, or none when the file does not exist.
    """
    if not path.is_file():
        return []
    # The same build wrote this file from the repository's papers, so it is not outside data.
    root = ET.parse(path).getroot()  # noqa: S314
    return [
        (e.findtext(f"{ATOM}title"), e.find(f"{ATOM}link").get("href"),
         e.findtext(f"{ATOM}summary"), e.findtext(f"{ATOM}updated"))
        for e in root.iter(f"{ATOM}entry")
    ]  # fmt: skip


def paper_lines(output_dir: Path) -> list[str]:
    """Return one line for each listed paper: its link, its status and its first sentence.

    The papers come from the papers feed. A paper in the published feed is published, and
    the line gives the date. Any other paper is a preprint. A draft (under ``drafts/``) is
    not listed, as the Research index does not list it.

    Args:
        output_dir: The site's output folder, after labinacan wrote the Research feeds.

    Returns:
        The lines, in the papers feed's order: newest first.

    Examples:
        >>> import tempfile
        >>> from labinacan.site.research_feeds import papers_feed
        >>> from types import SimpleNamespace as Paper
        >>> paper = Paper(published="2026-11-20", title="P", href="p/index.html",
        ...               summary="We ask. We answer.")
        >>> feed = papers_feed([paper], "https://x.org/", "X")
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     (Path(tmp) / "research").mkdir()
        ...     _ = (Path(tmp) / PAPERS_FEED).write_text(feed)
        ...     paper_lines(Path(tmp))
        ['- [P](https://x.org/research/p/index.html): preprint. We ask.']
    """
    published = _entries(output_dir / PUBLISHED_FEED)
    dates = {link: updated[:10] for _, link, _, updated in published}  # the day, from the time
    lines = []
    for title, link, summary, _ in _entries(output_dir / PAPERS_FEED):
        if "/research/drafts/" in link:
            continue
        status = f"published {dates[link]}" if link in dates else "preprint"
        lines.append(f"- [{title}]({link}): {status}. {first_sentence(summary)}")
    return lines


def llms_txt(output_dir: Path, common: dict, model_rows: Sequence[dict]) -> str:
    """Return the text of ``llms.txt`` for the site in ``output_dir``.

    Args:
        output_dir: The site's output folder, after the build wrote every page and feed.
        common: What every page's template gets: ``site_title``, ``site_url``,
            ``description`` and ``repo_url``.
        model_rows: The Models page's rows (``model_facts.models_view``), in its order.

    Returns:
        The file's text, in the llmstxt.org form.

    Examples:
        >>> import tempfile
        >>> common = {"site_url": "https://x.org/", "site_title": "X", "description": "a lab.",
        ...           "repo_url": "https://github.com/o/r"}
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     llms_txt(Path(tmp), common, []).splitlines()[:5]
        ['# X', '', '> A lab.', '', '## Project']
    """
    url, repo = common["site_url"], common["repo_url"]
    project = [
        f"- [{name}]({url}{path}): {note}"
        for name, path, note in PROJECT_PAGES
        if (output_dir / path).is_file()
    ]
    project += [f"- [{name}]({repo}/blob/main/{path}): {note}" for name, path, note in REPO_DOCS]
    models = [
        f"- [{r['name']}]({url}{r['href']}): {r['verified']:,} VERIFIED units"
        for r in model_rows
        if r["href"] and (output_dir / r["href"]).is_file()
    ]
    data = [
        f"- [{name}]({url}{path}): {note}"
        for name, path, note in DATA_FILES
        if (output_dir / path).is_file()
    ]
    sections = [("Project", project), ("Models", models), ("Papers", paper_lines(output_dir)),
                ("Literature and data", data)]  # fmt: skip
    body = "".join(
        f"\n## {title}\n\n" + "\n".join(lines) + "\n" for title, lines in sections if lines
    )
    summary = common["description"]  # "an agent-run …": the text after the project's name
    return f"# {common['site_title']}\n\n> {summary[:1].upper()}{summary[1:]}\n{body}"


def write_llms_txt(output_dir: Path, common: dict, model_rows: Sequence[dict]) -> None:
    """Write :data:`LLMS_TXT` in ``output_dir``, in UTF-8 on any locale.

    Args:
        output_dir: The site's output folder, after the build wrote every page and feed.
        common: What every page's template gets (:func:`llms_txt`).
        model_rows: The Models page's rows, in its order.

    Examples:
        >>> import tempfile
        >>> common = {"site_url": "https://x.org/", "site_title": "X", "description": "a lab.",
        ...           "repo_url": "https://github.com/o/r"}
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     write_llms_txt(Path(tmp), common, [])
        ...     (Path(tmp) / LLMS_TXT).read_text().startswith("# X")
        True
    """
    text = llms_txt(output_dir, common, model_rows)
    (output_dir / LLMS_TXT).write_bytes(text.encode())
