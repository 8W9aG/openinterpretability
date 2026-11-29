"""The page that the host serves for a path with no page (#3286)."""

from openinterpretability.builder.compiler import OWNED_PATHS, compile_site


def test_the_site_has_a_not_found_page_whose_links_work_at_any_path(tmp_path):
    compile_site([], tmp_path)
    page = (tmp_path / "404.html").read_text()
    assert "<title>Page not found · " in page and "Page not found</h1>" in page
    assert '<meta name="robots" content="noindex">' in page
    assert 'property="og:description"' in page  # the frame's metadata is on every page
    # It may be served at any depth, so no link may be relative to the page.
    links = [part.split('"', 1)[0] for part in page.split('href="')[1:]]
    absolute = ("http://", "https://", "#", "mailto:")
    assert links and all(link.startswith(absolute) for link in links), links
    assert any(link.endswith("/models/index.html") for link in links)
    assert "404.html" in OWNED_PATHS  # a build removes the old one first
