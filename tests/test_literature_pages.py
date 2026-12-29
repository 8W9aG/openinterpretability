"""The literature review as a subsection of Research, one page per review (#3293)."""

import json

import pytest
from labinacan.site.literature_pages import load_reviews

from openinterpretability.builder.compiler import compile_site
from tests.conftest import (
    REAL_REFERENCE_SECTIONS,
    real_reference_sections,
    review_headers,
    use_literature_folder,
)

REPO = "https://github.com/o/r"


def _folder(tmp_path):
    folder = tmp_path / "literature"
    folder.mkdir()
    (folder / "README.md").write_text(
        "# Literature review\n\nSee [A paper](a-paper.md), the [queue](queue.md#top), "
        "[the skill](../../.claude/skills/x/SKILL.md) and [the web](https://example.org).\n"
    )
    (folder / "a-paper.md").write_text("# A Paper (2026)\n\nBack to [the index](README.md).\n")
    (folder / "queue.md").write_text("# Queue\n\nNothing yet.\n")
    return folder


def test_each_file_is_a_page_and_links_between_them_stay_on_the_site(tmp_path):
    index, paper, queue = load_reviews(REPO, _folder(tmp_path))
    assert [r.href for r in (index, paper, queue)] == [
        "research/literature/index.html",
        "research/literature/a-paper.html",
        "research/literature/queue.html",
    ]
    assert (index.title, paper.title) == ("Literature review", "A Paper (2026)")
    assert 'href="a-paper.html"' in index.body and 'href="queue.html#top"' in index.body
    assert f'href="{REPO}/blob/main/.claude/skills/x/SKILL.md"' in index.body
    assert 'href="https://example.org"' in index.body
    assert 'href="index.html"' in paper.body and "<h1>" not in paper.body
    assert load_reviews(REPO, tmp_path / "missing") == []


def test_the_site_has_the_review_under_research(tmp_path, record, monkeypatch):
    import hashlib

    from labinacan.site.literature_pages import LITERATURE, MAP, map_text

    real_files = {p.name for p in LITERATURE.glob("*.md")}
    assert {"README.md", "queue.md", "beyond-top-activations.md"} <= real_files
    assert len(real_files) > 10

    # Build against a small fixture folder instead of all 397+ real reviews (#16018).
    folder = tmp_path / "literature"
    folder.mkdir()
    (folder / "README.md").write_text(
        "# Literature review\n\n| Page | Status | Why |\n| --- | --- | --- |\n"
        "| [Beyond](beyond-top-activations.md) (Author) | used | Why. |\n"
    )
    (folder / "queue.md").write_text("# Queue\n\nNothing yet.\n")
    (folder / "beyond-top-activations.md").write_text(
        "# Beyond top activations\n\n## Summary\n\nBack to [the index](README.md).\n"
    )
    digest = hashlib.sha256(map_text(folder / "beyond-top-activations.md").encode()).hexdigest()
    row = {"name": "beyond-top-activations", "x": 0.5, "y": 0.5, "sha256": digest}
    (folder / MAP).write_text(json.dumps({"model": "m", "reviews": [row]}))
    use_literature_folder(monkeypatch, folder)

    compile_site([record], tmp_path / "site")
    section = tmp_path / "site" / "research" / "literature"
    pages = {p.name for p in section.glob("*.html")}
    assert {"index.html", "queue.html", "beyond-top-activations.html"} <= pages
    research = (tmp_path / "site" / "research" / "index.html").read_text()
    assert 'href="literature/index.html"' in research
    page = (section / "beyond-top-activations.html").read_text()
    assert "Literature review</a>" in page and "docs/literature/beyond-top-activations.md" in page


def _mapped(tmp_path, sha=None):
    """A folder with two reviews in the index table, one of them in map.json."""
    import hashlib
    import json

    from labinacan.site.literature_pages import MAP, map_text

    folder = tmp_path / "literature"
    folder.mkdir(parents=True)
    (folder / "README.md").write_text(
        "# Literature review\n\n| Page | Status | Why |\n| --- | --- | --- |\n"
        "| [A](a.md) (X, 2026) | used | Why. |\n| [B](b.md) (Y, 2025) | planned | Why. |\n"
    )
    for name in "ab":
        (folder / f"{name}.md").write_text(f"# Paper {name}\n\n## Summary\n\nAbout {name}.\n")
    digest = sha or hashlib.sha256(map_text(folder / "a.md").encode()).hexdigest()
    row = {"name": "a", "x": 0.5, "y": 0.5, "sha256": digest}
    (folder / MAP).write_text(json.dumps({"model": "m", "reviews": [row]}))
    return folder


def test_the_map_places_reviews_whose_text_matches_and_lists_the_rest(tmp_path):
    from labinacan.site.literature_map_view import literature_map
    from labinacan.site.literature_pages import statuses

    folder = _mapped(tmp_path)
    assert statuses(folder) == {"a": "used", "b": "planned"}
    points, missing = literature_map(folder, load_reviews(REPO, folder))
    assert [(p.name, p.status) for p in points] == [("a", "used")]
    assert [r.name for r in missing] == ["b"]  # not in map.json; the index has no Summary
    changed = _mapped(tmp_path / "changed", sha="0" * 64)  # a's text changed since the map
    points, missing = literature_map(changed, load_reviews(REPO, changed))
    assert points == [] and [r.name for r in missing] == ["a", "b"]


def test_the_index_draws_the_map_and_the_reviews_not_placed(tmp_path):
    from labinacan.site.literature_map_view import map_view
    from labinacan.site.literature_pages import render_reviews

    folder, pages = _mapped(tmp_path), {}
    render_reviews(lambda href, template, **kw: pages.update({href: kw}),
                   load_reviews(REPO, folder), folder)  # fmt: skip
    index = pages["research/literature/index.html"]
    assert [p.name for p in index["points"]] == ["a"]
    view = map_view(folder, index["points"])  # placed reviews draw the map's view
    assert {key: index[key] for key in view} == view and view["callouts"]
    assert [r.name for r in index["missing"]] == ["b"]
    assert "points" not in pages["research/literature/a.html"]


def test_callouts_and_badges_never_overlap():
    """Cards stack in the margins; badges overlap no badge and no card (#4577)."""
    from labinacan.site.cluster_map import overlaps
    from labinacan.site.literature_map_view import Point, badges, callouts

    title = "A long title for one paper that wraps onto more than one line"
    near = [Point(n, title, "used", 300 + i, 300 + i, credit="A, B and C, 2026")
            for i, n in enumerate("abcd")]  # fmt: skip
    cards = callouts(near)
    boxes = [c.box for c in cards]
    assert not any(overlaps(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])
    regions = [{"number": n, "name": f"r{n}", "x": 0.1, "y": 0.5, "size": 3}
               for n in (1, 2, 3)]  # fmt: skip
    placed = badges(regions, cards)
    every = [b.box for b in placed]
    assert not any(overlaps(a, b) for i, a in enumerate(every) for b in every[i + 1 :])
    assert not any(overlaps(a, c) for a in every for c in boxes)


def test_the_repo_map_covers_every_review(monkeypatch):
    # Run labinacan.literature_map after adding or changing a review (#3294).
    from labinacan.literature_map_io import COMMAND
    from labinacan.site import literature_map_view as lmv
    from labinacan.site import literature_pages as lp
    from labinacan.site.cluster_map import overlaps
    from labinacan.site.literature_map_view import literature_map, map_view
    from labinacan.site.literature_pages import LITERATURE

    # Map coverage and overlap do not depend on PII redaction, tested separately below (#16018).
    monkeypatch.setattr(lp, "redact_text", lambda text: text)
    monkeypatch.setattr(lmv, "redact_text", lambda text: text)
    points, missing = literature_map(LITERATURE, review_headers(LITERATURE))
    names = ", ".join(r.name for r in missing)
    assert missing == [], f"run uv run --extra map {COMMAND}: {names}"
    assert len(points) >= 20
    view = map_view(LITERATURE, points)
    boxes = [b.box for b in view["badges"]] + [c.box for c in view["callouts"]]
    assert not any(overlaps(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])


def test_the_repo_map_has_regions_neighbours_and_the_queue():
    """map.json's fields since #4577: named regions, each review's neighbours, the queue."""
    from labinacan.site.literature_pages import LITERATURE, MAP, sections

    data = json.loads((LITERATURE / MAP).read_text())
    regions = data["regions"]
    assert [r["number"] for r in regions] == list(range(1, len(regions) + 1))
    assert {"number", "name", "x", "y", "size", "touches"} <= set(regions[0])
    names = [r["name"] for r in regions]
    parts = {part for name in names for part in name.split(" · ")}  # a tie names both (#5798)
    assert len(names) == len(set(names)) and parts <= set(sections(LITERATURE).values())
    numbers = {r["number"] for r in regions}
    assert all(r["region"] in numbers and len(r["neighbours"]) == 3 for r in data["reviews"])
    assert data["queued"] and all({"number", "title", "x", "y", "region"} <= set(q)
                                  for q in data["queued"])  # fmt: skip


def test_index_rows_credits_and_queued_titles_are_redacted(tmp_path):
    from labinacan.site.literature_map_view import map_view
    from labinacan.site.literature_pages import credits, review_rows
    from labinacan.site.pii import REMOVED_TEXT

    mail = "jane.doe@somemail.org"  # an address the site's redaction removes (test_pii.py)
    folder = tmp_path / "literature"
    folder.mkdir()
    (folder / "README.md").write_text(
        "| Page | Status | Why |\n| --- | --- | --- |\n"
        f"| [A paper](a-paper.md) (Doe, {mail}, 2026) | planned | Write to {mail}. |\n"
    )
    queued = [{"number": 1, "title": f"Review by {mail}", "x": 0.5, "y": 0.5}]
    (folder / "map.json").write_text(json.dumps({"queued": queued, "regions": []}))
    status, why = review_rows(folder)["a-paper"]
    assert status == "planned" and mail not in why and REMOVED_TEXT in why
    assert mail not in credits(folder)["a-paper"]
    title = map_view(folder, [])["queued"][0].title
    assert mail not in title and REMOVED_TEXT in title


def test_a_review_without_a_level_1_title_takes_its_file_name(tmp_path):
    folder = tmp_path / "literature"
    folder.mkdir()
    (folder / "README.md").write_text("# Literature review\n")
    (folder / "untitled.md").write_text("## Notes\n\nNo top heading.\n")
    _, review = load_reviews(REPO, folder)
    assert review.title == "untitled"
    assert "<h2>Notes</h2>" in review.body


def test_with_no_placed_review_the_index_gets_an_empty_map(tmp_path):
    import json

    from labinacan.site.literature_pages import MAP, render_reviews

    folder, pages = _mapped(tmp_path, sha="0" * 64), {}  # every review changed since the map
    data = json.loads((folder / MAP).read_text())
    data["queued"] = [{"number": 9, "title": "Queued", "x": 0.4, "y": 0.4}]  # with no point
    (folder / MAP).write_text(json.dumps(data))
    render_reviews(lambda href, template, **kw: pages.update({href: (template, kw)}),
                   load_reviews(REPO, folder), folder)  # fmt: skip
    template, index = pages["research/literature/index.html"]
    assert template == "literature.html" and index["points"] == []
    assert (index["queued"], index["callouts"], index["badges"]) == ([], [], [])
    assert index["called"] == set()


def test_real_reference_sections_and_review_headers_helpers(tmp_path):
    assert real_reference_sections(None) == frozenset()
    assert real_reference_sections(pytest.mark.real_reference_pages.mark) == (
        REAL_REFERENCE_SECTIONS
    )
    assert real_reference_sections(pytest.mark.real_reference_pages("papers").mark) == (
        frozenset({"papers"})
    )
    with pytest.raises(ValueError, match="Unknown real_reference_pages section\\(s\\): bogus"):
        real_reference_sections(pytest.mark.real_reference_pages("bogus").mark)

    assert review_headers(tmp_path / "missing") == []
    folder = tmp_path / "lit"
    folder.mkdir()
    (folder / "README.md").write_text("# *Index* title\n")
    (folder / "plain.md").write_text("\n## No top heading\n")
    headers = review_headers(folder)
    assert [(r.name, r.title, r.body) for r in headers] == [
        ("README", "Index title", ""),
        ("plain", "plain", ""),
    ]
