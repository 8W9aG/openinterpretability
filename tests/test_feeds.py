"""The site's sitemap, feed and robots.txt (``pages/feeds.py``, ``labinacan.site.feeds``)."""

import re
import xml.etree.ElementTree as ET

import pytest
from labinacan.site.feeds import NOINDEX

from openinterpretability.builder.compiler import compile_site
from openinterpretability.core.project import site_url
from tests.test_compiler import experiment

ATOM = "{http://www.w3.org/2005/Atom}"
SITEMAP = "{http://www.sitemaps.org/schemas/sitemap/0.9}"


def _records(record):
    return [
        experiment(record, idx=117, status="VERIFIED", counts=(10, 0, 5, 0), hours=2),
        experiment(record, idx=9, status="VERIFIED", counts=(10, 0, 5, 0), hours=5, text="Newer."),
        experiment(record, idx=4, status="REJECTED", counts=(3, 3, 1, 3), text="Fires on dates."),
    ]


def test_the_sitemap_lists_the_pages_but_not_the_redirects(tmp_path, record):
    compile_site(_records(record), tmp_path)
    locs = [e.text for e in ET.parse(tmp_path / "sitemap.xml").getroot().iter(f"{SITEMAP}loc")]
    assert site_url() in locs  # the home page, at the site's root
    assert any(loc.endswith("/L3/N117.html") for loc in locs)  # the unit page
    assert any("/L3/N117-positive/" in loc for loc in locs)  # the experiment page
    for loc in locs:
        page = tmp_path / (loc.removeprefix(site_url()) or "index.html")
        assert not NOINDEX.search(page.read_text(encoding="utf-8"))
    assert f"Sitemap: {site_url()}sitemap.xml" in (tmp_path / "robots.txt").read_text()


def test_the_feed_holds_only_verified_experiments_newest_first(tmp_path, record):
    compile_site(_records(record), tmp_path)
    root = ET.parse(tmp_path / "feed.xml").getroot()
    entries = root.findall(f"{ATOM}entry")
    titles = [e.find(f"{ATOM}title").text for e in entries]
    assert len(entries) == 2 and titles[0].endswith("/L3/N9-positive VERIFIED")
    assert entries[0].find(f"{ATOM}summary").text == "Newer."
    assert root.find(f"{ATOM}updated").text == entries[0].find(f"{ATOM}updated").text
    link = entries[0].find(f"{ATOM}link").get("href")
    assert link.startswith(site_url()) and (tmp_path / link.removeprefix(site_url())).exists()
    raw = (tmp_path / "feed.xml").read_text(encoding="utf-8")
    assert "</summary>\n  </entry>\n" in raw


def test_an_unchanged_registry_rebuilds_the_same_files(tmp_path, record):
    for name in ("a", "b"):
        compile_site(_records(record), tmp_path / name)
    for file in ("sitemap.xml", "feed.xml", "robots.txt"):
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()


def test_every_page_links_the_feed(tmp_path, record):
    compile_site(_records(record), tmp_path)
    assert 'type="application/atom+xml"' in (tmp_path / "index.html").read_text()


def test_a_sitemap_with_more_pages_than_it_holds_is_an_error(tmp_path, monkeypatch):
    from labinacan.site import feeds as site_feeds

    monkeypatch.setattr(site_feeds, "SITEMAP_LIMIT", 1)
    pages = [tmp_path / "index.html", tmp_path / "about.html"]
    for page in pages:
        page.write_text("<html></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="2 pages: split the sitemap, which holds 1"):
        site_feeds.sitemap(pages, tmp_path, "https://example.org/")


def test_the_feed_file_is_named_exactly(tmp_path, record):
    from types import SimpleNamespace

    from openinterpretability.builder.pages import feeds

    feeds.write_feeds(SimpleNamespace(output_dir=tmp_path, pages=[]), [],
                      {"site_url": "https://x.org/", "site_title": "X", "description": "D.",
                       "repo_url": "https://github.com/o/r"})  # fmt: skip
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "feed.xml",
        "llms.txt",
        "robots.txt",
        "sitemap.xml",
    ]
    expected = feeds.feed([], "https://x.org/", "X")
    assert "<updated>1970-01-01T00:00:00Z</updated>" in expected
    assert (tmp_path / "feed.xml").read_bytes() == expected.encode()


# llms.txt (builder/pages/llms_txt.py, #6666)
LLMS_LINE = re.compile(r"^- \[([^\]]+)\]\((https?://[^)]+)\)(?:: (.+))?$")


def _paper(papers, slug: str, title: str, status: str) -> None:
    folder = papers / slug
    folder.mkdir(parents=True)
    abstract = f"We ask about {slug}. Then we answer it."
    (folder / "README.md").write_text(f"# {title}\n\n{abstract}\n\n**Status:** {status}\n")


def _site_with_papers(tmp_path, record):
    papers = tmp_path / "papers"
    _paper(papers, "old", "Old paper", "Published 2026-11-02. Changes are in the addenda.")
    _paper(papers, "new", "New paper", "Preprint. Work left: #1 (more seeds).")
    _paper(papers, "wip", "Draft paper", "Preprint. Work left: #2 (all of it).")
    (papers / "README.md").write_text(
        "- 2026-11-20: [New](new/README.md)\n- 2026-11-01: [Old](old/README.md)\n"
        "- Draft: [Draft](wip/README.md)\n"
    )
    out = tmp_path / "site"
    compile_site(_records(record), out, papers_dir=papers)
    return out


def _sections(text: str) -> dict[str, list[tuple[str, str, str]]]:
    """Parse ``text`` in the llmstxt.org form; fail on any line out of that form."""
    lines = text.splitlines()
    assert lines[0].startswith("# ") and lines[1] == "" and lines[2].startswith("> ")
    sections, current = {}, None
    for line in lines[3:]:
        if line.startswith("## "):
            current = sections.setdefault(line[3:], [])
        elif line:
            match = LLMS_LINE.match(line)
            assert match and current is not None, line
            current.append(match.groups())
    return sections


def test_llms_txt_lists_the_project_models_papers_and_data(tmp_path, record):
    from openinterpretability.core.project import project_links

    out = _site_with_papers(tmp_path, record)
    text = (out / "llms.txt").read_text(encoding="utf-8")
    summary = project_links()["description"]
    assert text.startswith(f"# Open Interpretability\n\n> {summary[0].upper()}{summary[1:]}\n")
    sections = _sections(text)
    assert list(sections) == ["Project", "Models", "Papers", "Literature and data"]
    for lines in sections.values():
        for _, url, _ in lines:
            if url.startswith(site_url()):  # each link into the site names a file it wrote
                assert (out / url.removeprefix(site_url())).is_file(), url
    project = {name: url for name, url, _ in sections["Project"]}
    assert project["Protocol"].endswith("/blob/main/docs/PROTOCOL.md")
    model = next(line for line in sections["Models"] if line[0] == "Qwen/Qwen2.5-0.5B")
    assert model[2] == "2 VERIFIED units"
    assert [(name, note) for name, _, note in sections["Papers"]] == [
        ("New paper", "preprint. We ask about new."),
        ("Old paper", "published 2026-11-02. We ask about old."),
    ]  # newest first, with no draft
    assert {name for name, _, _ in sections["Literature and data"]} >= {
        "Registry data",
        "Data manifest",
        "Feed of VERIFIED units",
        "Papers feed",
    }


def test_llms_txt_rebuilds_byte_for_byte(tmp_path, record):
    first = (_site_with_papers(tmp_path / "a", record) / "llms.txt").read_bytes()
    assert (_site_with_papers(tmp_path / "b", record) / "llms.txt").read_bytes() == first


def test_llms_txt_leaves_out_what_the_build_did_not_write(tmp_path):
    from openinterpretability.builder.pages.llms_txt import llms_txt

    common = {"site_url": "https://x.org/", "site_title": "X", "description": "a lab.",
              "repo_url": "https://github.com/o/r"}  # fmt: skip
    (tmp_path / "about.html").write_text("<p>")
    (tmp_path / "research" / "literature").mkdir(parents=True)
    (tmp_path / "research" / "literature" / "index.html").write_text("<p>")
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "index.html").write_text("<p>")
    rows = [{"name": "m", "href": "m/index.html", "verified": 1234},
            {"name": "gone", "href": "gone/index.html", "verified": 1},
            {"name": "none", "href": None, "verified": 0}]  # fmt: skip
    assert llms_txt(tmp_path, common, rows) == (
        "# X\n\n> A lab.\n\n## Project\n\n"
        "- [About](https://x.org/about.html): what the project is, how a claim is tested, "
        "and the licence\n"
        "- [Protocol](https://github.com/o/r/blob/main/docs/PROTOCOL.md): "
        "the rules that decide each verdict\n"
        "- [Research questions](https://github.com/o/r/blob/main/docs/research-questions.md): "
        "the open questions of the project\n"
        "\n## Models\n\n- [m](https://x.org/m/index.html): 1,234 VERIFIED units\n"
        "\n## Literature and data\n\n- [Literature review](https://x.org/research/literature/"
        "index.html): one page for each paper or post that the project reviewed\n"
    )
