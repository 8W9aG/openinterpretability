"""Sister heads on the site: the head page's view, the model page's graph, a built page (#7683)."""

from types import SimpleNamespace as NS

from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.figures.sister_graph import sister_graphs
from openinterpretability.builder.pages.head_sister_view import by_source, head_sister_view
from openinterpretability.core.identifiers import HeadIdentifier
from openinterpretability.crossmodel.head_sisters import HeadSisterRow


def _row(slug, other, matches, rotated=0.2, null=(0, ())):
    """A head row. Each match is ``(layer, head, pearson, back_slug, back_pearson)``."""
    keys = ("layer", "head_idx", "pearson", "back_slug", "back_pearson")
    return HeadSisterRow.model_validate(
        {
            "slug": slug, "other": other, "model_revision": None, "other_revision": None,
            "corpus": "c", "corpus_sha256": "0", "tokens": 1234, "coverage": 0.9,
            "matches": [dict(zip(keys, m, strict=True)) for m in matches],
            "rotated": rotated, "layers": 4, "other_layers": 8,
            "null_shifts": null[0], "null_hits": list(null[1]),
        }
    )  # fmt: skip


A, B = "org--a/L1/H2", "org--b/L3/H0"
HEAD = NS(is_head=True, layer=1, idx=2)


def test_a_head_row_reads_as_a_pole_row_for_the_graph():
    row = _row(A, "org/b", [(3, 0, 0.6, A, 0.6)], rotated=0.3)
    assert (row.top.slug(row.other), row.reference, row.estimated) == (B, 0.3, False)
    assert _row(A, "org/b", []).top is None


def test_by_source_groups_rows_by_their_head():
    one, two, three = _row(A, "org/b", []), _row(A, "org/c", []), _row(B, "org/a", [])
    assert by_source([one, two, three]) == {A: [one, two], B: [three]}


def test_a_head_page_lists_its_matches_its_sister_and_who_matched_it():
    own = _row(A, "org/b", [(3, 0, 0.6, A, 0.6), (2, 1, 0.4, "org--a/L0/H0", 0.5)])
    back = _row(B, "org/a", [(1, 2, 0.6, B, 0.6)])
    weak = _row("org--c/L0/H0", "org/a", [(0, 0, 0.5, "x", 0.5), (1, 2, 0.3, "y", 0.3)])
    studied = {"models/org--b/L3/H0.html"}
    view = head_sister_view("org--a", HEAD, by_source([own, back, weak]), studied)
    (r,) = view["rows"]
    assert r["row"] is own
    assert (r["sister"], r["sister_href"]) == (B, "models/org--b/L3/H0.html")
    first, second = r["matches"]
    assert (first["href"], first["mutual"]) == ("models/org--b/L3/H0.html", True)
    assert (second["href"], second["mutual"]) == (None, False)  # no page for org--b/L2/H1
    by = {x["row"].slug: x for x in view["named_by"]}
    assert set(by) == {B, "org--c/L0/H0"}
    assert (by[B]["sister"], by[B]["m"].pearson) == (True, 0.6)
    assert by[B]["href"] == "models/org--b/L3/H0.html"
    assert (by["org--c/L0/H0"]["sister"], by["org--c/L0/H0"]["href"]) == (False, None)
    assert by["org--c/L0/H0"]["m"].pearson == 0.3


def test_a_head_with_no_sister_has_no_sister_link():
    # Mutual but under the rotated reference: a best match, not a sister.
    row = _row(A, "org/b", [(3, 0, 0.25, A, 0.25)], rotated=0.3)
    (r,) = head_sister_view("org--a", HEAD, {A: [row]}, set())["rows"]
    assert (r["sister"], r["sister_href"]) == (None, None)


def test_only_a_head_named_by_a_row_gets_a_view():
    rows = {A: [_row(A, "org/b", [(3, 0, 0.6, A, 0.6)])]}
    assert head_sister_view("org--a", NS(is_head=False), rows, set()) is None
    assert head_sister_view("org--a", NS(is_head=True, layer=0, idx=0), rows, set()) is None


def test_the_head_graph_links_heads_to_their_pages_and_has_no_match_pages():
    rows = by_source([_row(A, "org/b", [(3, 0, 0.6, A, 0.6)])])
    model = NS(name="org/a", slug="org--a", n_layers=4)
    (g,) = sister_graphs(model, rows, studied={"models/org--a/L1/H2.html"})
    assert (g["other"], g["n_sisters"], g["index"]) == ("org/b", 1, None)
    nodes = {n["label"]: n["href"] for n in g["nodes"]}
    assert nodes == {"L1/H2": "models/org--a/L1/H2.html", "L3/H0": None}
    (line,) = g["lines"]
    assert line["sister"] and line["href"] is None
    assert g["sisters"][0]["href"] is None


def test_a_layers_heads_sit_in_head_order():
    rows = by_source([
        _row(f"org--a/L1/H{h}", "org/b", [(0, h, 0.5, "x", 0.5)]) for h in (10, 2)
    ])  # fmt: skip
    (g,) = sister_graphs(NS(name="org/a", slug="org--a", n_layers=4), rows, set())
    left = [n for n in g["nodes"] if n["x"] < 300]
    assert [n["label"] for n in sorted(left, key=lambda n: n["x"])] == ["L1/H2", "L1/H10"]


def _head_record(record, model, layer, head):
    ident = HeadIdentifier(model_name=model, layer=layer, head_idx=head)
    sub = record.submission.model_copy(update={"identifier": ident})
    return record.model_copy(update={"submission": sub})


def test_a_built_head_page_shows_its_sister_heads(tmp_path, record):
    a = _head_record(record, "org/a", 1, 2)
    b = _head_record(record, "org/b", 3, 0)
    rows = by_source([
        _row(A, "org/b", [(3, 0, 0.6, A, 0.6)], null=(100, [4, 9])),
        _row(B, "org/a", [(1, 2, 0.6, B, 0.6)]),
    ])  # fmt: skip
    site = tmp_path / "site"
    compile_site([a, b], site, head_sister_rows=rows)
    page = (site / "models/org--a/L1/H2.html").read_text()
    assert "Sister heads" in page
    assert 'href="../../../models/org--b/L3/H0.html"' in page
    assert "null 2/100" in page
    assert "Matched from" in page
    model_page = (site / "models/org--a/index.html").read_text()
    assert "Sister heads" in model_page
    assert "open-interpretability head-sisters" in model_page
    assert "Sister neurons" not in model_page  # no pole rows, so no pole graph


def test_the_head_graph_places_heads_by_relative_depth_and_spreads_a_full_layer():
    # 30 heads in layer 1 of org/a (4 layers), each matched in layer 3 of org/b (8 layers).
    rows = by_source([
        _row(f"org--a/L1/H{h}", "org/b", [(3, 0, 0.6, f"org--a/L1/H{h}", 0.6)]) for h in range(30)
    ])  # fmt: skip
    (g,) = sister_graphs(NS(name="org/a", slug="org--a", n_layers=4), rows, set())
    nodes = {n["label"]: n for n in g["nodes"]}
    # The spread is 2 × SPREAD over 29 gaps, so the first two heads are 4.1 apart.
    assert (nodes["L1/H0"]["x"], nodes["L1/H1"]["x"]) == (130.0, 134.1)
    # org/b's depth comes from the rows (8 layers), not from its deepest match (4).
    assert nodes["L3/H0"]["y"] == 176.3
    assert {t["anchor"] for t in g["ticks"][:4]} == {"end"}
    assert {t["anchor"] for t in g["ticks"][-4:]} == {"start"}
    assert g["depth_gap"] == 0.095  # |1/3 − 3/7|, to three places
