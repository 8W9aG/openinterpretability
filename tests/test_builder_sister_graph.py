"""Edge selection in the cross-model sister graph."""

from openinterpretability.builder.figures.sister_graph import sister_graphs
from openinterpretability.crossmodel.sisters import SisterRow


def _row(slug, other, matches, rotated=0.1):
    keys = ("layer", "neuron_idx", "pole", "pearson", "back_slug", "back_pearson")
    return SisterRow.model_validate(
        {
            "slug": slug,
            "other": other,
            "model_revision": None,
            "other_revision": None,
            "corpus": "c",
            "corpus_sha256": "0",
            "tokens": 10,
            "coverage": 1.0,
            "matches": [dict(zip(keys, m, strict=True)) for m in matches],
            "rotated": rotated,
        }
    )


def test_a_row_without_matches_draws_no_edge():
    rows = {"org--a/L1/N1-positive": [_row("org--a/L1/N1-positive", "org/b", [])]}
    model = type("M", (), {"name": "org/a", "slug": "org--a", "n_layers": 2})()
    assert sister_graphs(model, rows, studied=set()) == []


def test_a_weaker_match_for_the_same_pair_keeps_the_stronger_edge():
    a, b = "org/a", "org/b"
    slug = "org--a/L1/N1-positive"
    rows = {
        slug: [
            _row(slug, b, [(2, 3, "positive", 0.7, "org--b/L0/N0-positive", 0.7)]),
            _row(slug, b, [(2, 3, "positive", 0.4, "org--b/L0/N0-positive", 0.4)]),
        ]
    }
    model = type("M", (), {"name": a, "slug": "org--a", "n_layers": 2})()
    (g,) = sister_graphs(model, rows, studied=set())
    assert g["n_edges"] == 1 and g["n_sisters"] == 0
    assert g["lines"][0]["label"].endswith("r 0.70")
    assert g["index"] == "models/org--a/sisters.html"  # #6639
    assert g["lines"][0]["href"] is None  # a best match that isn't a sister has no page
    assert " C320.0 " in g["lines"][0]["d"]  # midpoint of COLUMNS (190, 450)
    assert [t["label"] for t in g["ticks"] if t["anchor"] == "start"] == ["L0", "L1", "L2"]


def test_an_empty_row_does_not_hide_the_next_and_an_estimate_is_marked():
    a, b = "org/a", "org/b"
    slug = "org--a/L1/N1-positive"
    estimated = _row(slug, b, [(2, 3, "positive", 0.7, slug, 0.7)], rotated=None)
    estimated = estimated.model_copy(update={"rotated_estimate": 0.2})
    rows = {slug: [_row(slug, b, []), estimated]}
    model = type("M", (), {"name": a, "slug": "org--a", "n_layers": 2})()
    (g,) = sister_graphs(model, rows, studied=set())
    assert g["n_edges"] == 1 and g["n_sisters"] == 1
    assert "'estimated': True" in str(g)
