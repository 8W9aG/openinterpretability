"""Pages outside the model tree: About, Changelog, Research and Posts (pages/sections.py)."""

import os

from labinacan.site import paper_pdf

from openinterpretability.builder.compiler import compile_site


def test_an_install_without_a_changelog_builds_no_changelog_page(tmp_path, monkeypatch):
    from labinacan.site import sections as generic

    monkeypatch.setattr(generic, "load_versions", lambda repo_url: [])
    compile_site([], tmp_path)
    assert (tmp_path / "about.html").exists()
    assert not (tmp_path / "changelog.html").exists()


def test_an_interactive_post_is_copied_as_it_is_and_not_rendered(tmp_path):
    posts = tmp_path / "posts"
    folder = posts / "live"
    folder.mkdir(parents=True)
    (folder / "README.md").write_text("# Live post\n\nTry it.\n")
    (folder / "index.html").write_text("<!doctype html><p>own page")
    (posts / "README.md").write_text("# Posts\n\n- 2026-11-20: [Live post](live/README.md)\n")
    out = tmp_path / "dist"
    compile_site([], out, posts_dir=posts)
    assert (out / "posts" / "live" / "index.html").read_text() == "<!doctype html><p>own page"
    assert "Live post" in (out / "posts" / "index.html").read_text()


def test_this_repos_own_sections_are_about_and_the_explanations(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from openinterpretability import DISTRIBUTION
    from openinterpretability.builder.pages import sections
    from openinterpretability.core.licenses import DATA_TERMS
    from openinterpretability.core.schemas import ReviewPolicy

    seen = {}
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv(paper_pdf.PDF_CACHE_ENV, raising=False)
    monkeypatch.setattr(sections, "metadata", lambda dist: {"License-Expression": f"L:{dist}"})
    monkeypatch.setattr(sections, "taxonomy_rows", lambda url: f"taxonomy:{url}")
    monkeypatch.setattr(sections, "write_brand", lambda out: [f"brand:{out}"])
    monkeypatch.setattr(sections, "copy_schemas", lambda out: [f"schema:{out}"])
    explain = lambda r, views, units: seen.update(explained=(r, views, units))  # noqa: E731
    monkeypatch.setattr(sections, "render_explanations", explain)
    fix = lambda r, views: seen.update(fixed=(r, views))  # noqa: E731
    monkeypatch.setattr(sections, "render_fixes", fix)

    def common(render, report, own, **kw):
        seen["kw"] = kw
        seen["pdf_cache"] = paper_pdf.cache_dir()
        for section in own:
            section(render)

    monkeypatch.setattr(sections, "render_sections", common)

    class Render:
        common, output_dir, pages = {"repo_url": "R"}, tmp_path, []

        def __call__(self, href, template, **kw):
            self.pages.append((href, template, kw))

    render, report = Render(), SimpleNamespace(pages=[])
    sections.render_reference_pages(render, tmp_path / "p", report, True, iter(["view"]),
                                    tmp_path / "q", {"u"}, iter(["fix"]))  # fmt: skip
    about = {"policy": ReviewPolicy(), "license": f"L:{DISTRIBUTION}",
             "taxonomy": "taxonomy:R", **DATA_TERMS}  # fmt: skip
    assert render.pages == [("about.html", "about.html", about), ("404.html", "404.html", {})]
    assert report.pages == [f"schema:{tmp_path}", f"brand:{tmp_path}"]
    assert seen["explained"] == (render, ["view"], {"u"})
    assert seen["fixed"] == (render, ["fix"])
    # The PDFs are kept in the folder that the deploy restores, not in ~/.cache/<command>.
    assert seen["pdf_cache"] == tmp_path / "cache" / "openinterpretability" / "paper-pdf"
    assert paper_pdf.PDF_CACHE_ENV not in os.environ  # and the variable is gone after
    assert seen["kw"] == {"papers_dir": tmp_path / "p", "posts_dir": tmp_path / "q", "pdfs": True,
                          "research_index": {"explained": True, "fixed": True}}  # fmt: skip
    monkeypatch.setenv(paper_pdf.PDF_CACHE_ENV, "off")
    sections.render_reference_pages(render, None, report)  # the defaults: no PDFs, no explanations
    assert seen["pdf_cache"] is None  # a value that is set already stays
    assert os.environ[paper_pdf.PDF_CACHE_ENV] == "off"
    assert seen["kw"] == {"papers_dir": None, "posts_dir": None, "pdfs": False,
                          "research_index": {"explained": False, "fixed": False}}  # fmt: skip


def test_fix_readme_links_rewrites_only_unbuilt_non_section_readme_links(tmp_path):
    from openinterpretability.builder.pages.sections import fix_readme_links

    (tmp_path / "index.html").write_text("home")
    (tmp_path / "models" / "index.html").parent.mkdir(parents=True)
    (tmp_path / "models" / "index.html").write_text("models")
    paper = tmp_path / "research" / "p" / "index.html"
    paper.parent.mkdir(parents=True)
    paper.write_text(
        "<p>α "
        '<a href="../../docs/codebook/index.html">cb</a> '
        '<a href="../../index.html">home</a> '
        '<a href="../../models/index.html">models</a> '
        '<a href="../missing/index.html">typo</a> '
        '<a href="../../../outside/index.html">out</a> '
        '<a href="https://example.org/docs/index.html">ext</a> '
        '<a href="https://example.org/../../../../docs/codebook/index.html">ext2</a> '
        '<a href="/docs/codebook/index.html">abs</a> '
        '<a href="../../docs/notes.md">md</a></p>'
    )
    draft_post = tmp_path / "posts" / "drafts" / "d" / "index.html"
    draft_post.parent.mkdir(parents=True)
    draft_post.write_text('<a href="../../../docs/codebook/index.html">cb</a>')
    clean = tmp_path / "research" / "clean" / "index.html"
    clean.parent.mkdir(parents=True)
    clean.write_text('<a href="../../index.html">home</a>')
    index = tmp_path / "research" / "index.html"
    index.write_text('<a href="docs/codebook/index.html">idx</a>')
    other = tmp_path / "research" / "p" / "other.html"
    other.write_text('<a href="../../docs/codebook/index.html">other</a>')
    model = tmp_path / "models" / "m" / "index.html"
    model.parent.mkdir(parents=True)
    model.write_text('<a href="../../docs/codebook/index.html">model</a>')

    pages = ["not-a-path", paper, draft_post, clean, index, other, model]
    changed = fix_readme_links(tmp_path, pages, "https://example.org/repo")
    assert changed == 2
    html = paper.read_text()
    assert 'href="https://example.org/repo/blob/main/docs/codebook/README.md"' in html
    assert 'href="../../docs/codebook/index.html"' not in html
    assert "α " in html
    assert 'href="../../index.html"' in html
    assert 'href="../../models/index.html"' in html
    assert 'href="../missing/index.html"' in html
    assert 'href="../../../outside/index.html"' in html
    assert 'href="https://example.org/docs/index.html"' in html
    assert 'href="https://example.org/../../../../docs/codebook/index.html"' in html
    assert 'href="/docs/codebook/index.html"' in html
    assert 'href="../../docs/notes.md"' in html
    assert draft_post.read_text() == (
        '<a href="https://example.org/repo/blob/main/docs/codebook/README.md">cb</a>'
    )
    assert clean.read_text() == '<a href="../../index.html">home</a>'
    assert index.read_text() == '<a href="docs/codebook/index.html">idx</a>'
    assert other.read_text() == '<a href="../../docs/codebook/index.html">other</a>'
    assert model.read_text() == '<a href="../../docs/codebook/index.html">model</a>'


def test_compiled_site_has_no_broken_links_for_docs_readme_or_unstudied_pending(tmp_path, record):
    import importlib.util
    from pathlib import Path

    from openinterpretability.builder.registry import pending
    from tests.test_compiler import experiment

    script = Path(__file__).resolve().parents[1] / "scripts" / "check_site_links.py"
    spec = importlib.util.spec_from_file_location("check_site_links", script)
    links = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(links)

    papers = tmp_path / "papers"
    for slug, body in (
        ("other", "# Other\n\nSummary.\n"),
        (
            "main-paper",
            "# Main\n\nSee [codebook](../../docs/codebook/README.md) and "
            "[other](../other/README.md).\n",
        ),
    ):
        (papers / slug).mkdir(parents=True)
        (papers / slug / "README.md").write_text(body)
    (papers / "README.md").write_text(
        "# Papers\n\n"
        "- 2026-12-01: [Main](main-paper/README.md)\n"
        "- 2026-11-30: [Other](other/README.md)\n"
    )

    records = [experiment(record, idx=1, status="VERIFIED", counts=(10, 0, 5, 0))]
    slug = record.submission.identifier.model_name.replace("/", "--")
    unstudied = pending.parse({
        "number": 6331, "url": "https://github.com/o/r/pull/6331",
        "headRefName": f"experiment/{slug}-L0-N1582-positive",
        "isCrossRepository": False, "isDraft": False, "createdAt": "2026-11-23T12:09:09Z",
    })  # fmt: skip
    out = tmp_path / "dist"
    compile_site(records, out, papers_dir=papers, pending=[unstudied])
    # compile_site skips CSS, and conftest skips CHANGELOG.md; stub both for check_site_links.
    (out / "assets").mkdir(exist_ok=True)
    (out / "assets" / "site.css").write_text("")
    (out / "changelog.html").write_text("")

    assert links.broken_links(out) == []
    paper_html = (out / "research" / "main-paper" / "index.html").read_text()
    assert "blob/main/docs/codebook/README.md" in paper_html
    assert "../../docs/codebook/index.html" not in paper_html
    assert 'href="../other/index.html"' in paper_html
    model_html = (out / "models" / slug / "index.html").read_text()
    assert "N1582.html" not in model_html
    assert 'href="https://github.com/o/r/pull/6331"' in model_html
