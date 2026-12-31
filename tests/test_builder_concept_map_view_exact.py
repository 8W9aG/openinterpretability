"""Exact outputs of the shared concept map view, to kill its mutants (#6491)."""

import json
from types import SimpleNamespace

import pytest

from openinterpretability.builder.figures import concept_map_view as cmv
from openinterpretability.builder.figures.concept_map_view import (
    HEIGHT,
    WHY_CHARS,
    WIDTH,
    MapPoint,
    atlas_view,
    load_maps,
    map_view,
)

A, B = "org/A", "org/B"
GREY = "no VERIFIED member, so no name"


def _standing(status, text="Reads code. More text.", readings=(1,)):
    """A fake standing with one lead explanation."""
    submission = SimpleNamespace(natural_language_explanation=text)
    lead = SimpleNamespace(record=SimpleNamespace(submission=submission))
    return SimpleNamespace(status=status, readings=list(readings), lead=lead)


def _model(name, units):
    """A fake model: ``units`` maps (layer, neuron) to the standings by pole."""
    neurons = [SimpleNamespace(layer=layer, idx=idx, standings=s)
               for (layer, idx), s in units.items()]  # fmt: skip
    return SimpleNamespace(name=name, layers=[SimpleNamespace(neurons=neurons)])


def _point(model, layer, neuron, pole, cluster, x, y, first=None):
    """One raw point of the shared map."""
    p = {"model": model, "layer": layer, "neuron": neuron, "pole": pole,
         "cluster": cluster, "x": x, "y": y}  # fmt: skip
    if first is not None:
        p["first"] = first
    return p


def _found():
    """A shared map with three regions and points from two models."""
    clusters = [
        {"id": 0, "size": 1, "name": "small", "verified": True},
        {"id": 5, "size": 3, "name": "big", "verified": False},
        {"id": 3, "size": 3, "name": "mid", "verified": True},
    ]
    points = [
        _point(A, 1, 2, "positive", 3, 0.0, 1.0, "2024-03"),
        _point(A, 1, 2, "negative", 3, 1.0, 0.0, "2024-01"),
        _point(A, 4, 9, "positive", 3, 0.5, 0.5),
        _point(B, 0, 7, "positive", 5, 0.25, 0.75, "2024-02"),
        _point(B, 0, 8, "negative", 5, 0.75, 0.25, "2024-02"),
        _point(B, 2, 1, "positive", 5, 0.5, 0.0, "2025"),
        _point(A, 6, 6, "positive", 0, 0.25, 0.25, "2023"),
    ]
    coverage = {"models": {A: {"poles": 4, "coverage": 0.5, "regions": {"3": 2, "0": 1}}},
                "pairs": [[A, B, 0.25]]}  # fmt: skip
    return {"clusters": clusters, "points": points, "models": [A, B], "coverage": coverage}


def _models():
    """Model A with standings on two neurons, model B with one."""
    a = _model(A, {(1, 2): {"positive": _standing("VERIFIED"),
                            "negative": _standing("REJECTED", "No stop here")},
                   (4, 9): {"negative": _standing("VERIFIED")}})  # fmt: skip
    b = _model(B, {(0, 7): {"positive": _standing("CONTESTED", readings=())}})
    return a, b


def test_load_maps_reads_the_shared_file(tmp_path):
    """It reads ``shared.json`` as UTF-8 JSON."""
    (tmp_path / "shared.json").write_text(json.dumps({"a": "é"}), encoding="utf-8")
    assert load_maps(tmp_path) == {"a": "é"}
    assert load_maps(str(tmp_path)) == {"a": "é"}


def test_load_maps_is_none_with_no_file(tmp_path):
    """No file, or a folder in its place, gives None."""
    assert load_maps(tmp_path) is None
    (tmp_path / "shared.json").mkdir()
    assert load_maps(tmp_path) is None


def test_load_maps_reads_utf8_on_any_locale(tmp_path, monkeypatch):
    """The read names its encoding, so a non-UTF-8 default does not change it."""
    import pathlib

    (tmp_path / "shared.json").write_bytes(json.dumps({"a": "é"}, ensure_ascii=False).encode())
    seen = []
    real = pathlib.Path.read_text

    def spy(self, *args, **kwargs):
        seen.append((args, kwargs))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", spy)
    assert load_maps(tmp_path) == {"a": "é"}
    assert seen == [((), {"encoding": "utf-8"})]


def test_shape_of_each_status():
    """Each status has its mark; an unknown one is a dot."""
    base = dict(x=0, y=0, href="h", label="l", cluster=0)
    assert MapPoint(status="VERIFIED", **base).shape == "circle"
    assert MapPoint(status="unstudied", **base).shape == "dot"


def test_xy_maps_the_corners():
    """The unit square maps inside the padding, with y flipped."""
    assert cmv._xy({"x": 0.0, "y": 1.0}) == (24.0, 24.0)
    assert cmv._xy({"x": 1.0, "y": 0.0}) == (696.0, 456.0)
    assert cmv._xy({"x": 0.25, "y": 0.75}) == (192.0, 132.0)


def test_regions_order_number_slot_and_name():
    """Regions sort by size then id; only VERIFIED ones get a slot and a name."""
    order, number, slot, named = cmv._regions(_found())
    assert [c["id"] for c in order] == [3, 5, 0]
    assert number == {3: 1, 5: 2, 0: 3}
    assert slot == {1: 1, 3: 2}
    assert named == {3: "mid", 5: GREY, 0: "small"}


def test_points_exact():
    """Every field of every point, on model A's page."""
    a, b = _models()
    standings = cmv._standings([a, b])
    got = cmv._points(_found(), standings, A)
    want = [
        MapPoint(
            24.0,
            24.0,
            "models/org--A/L1/N2.html",
            "L1/N2+",
            "VERIFIED",
            3,
            1,
            "mid",
            A,
            True,
            5,
            "Reads code.",
        ),
        MapPoint(
            696.0,
            456.0,
            "models/org--A/L1/N2.html",
            "L1/N2−",
            "REJECTED",
            3,
            1,
            "mid",
            A,
            True,
            2,
            "No stop here",
        ),
        MapPoint(
            360.0,
            240.0,
            "models/org--A/L4/N9.html",
            "L4/N9+",
            "unstudied",
            3,
            1,
            "mid",
            A,
            True,
            0,
            "",
        ),
        MapPoint(
            192.0,
            132.0,
            "models/org--B/L0/N7.html",
            "L0/N7+",
            "CONTESTED",
            5,
            0,
            GREY,
            B,
            False,
            3,
            "",
        ),
        MapPoint(
            528.0,
            348.0,
            "models/org--B/L0/N8.html",
            "L0/N8−",
            "unstudied",
            5,
            0,
            GREY,
            B,
            False,
            4,
            "",
        ),
        MapPoint(
            360.0,
            456.0,
            "models/org--B/L2/N1.html",
            "L2/N1+",
            "unstudied",
            5,
            0,
            GREY,
            B,
            False,
            6,
            "",
        ),
        MapPoint(
            192.0,
            348.0,
            "models/org--A/L6/N6.html",
            "L6/N6+",
            "unstudied",
            0,
            2,
            "small",
            A,
            True,
            1,
            "",
        ),
    ]
    assert got == want


def test_points_with_no_own_model_are_all_own():
    """With no page model, every point counts as its own."""
    got = cmv._points(_found(), {}, None)
    assert all(p.own for p in got)
    assert [p.status for p in got] == ["unstudied"] * 7


def test_points_of_an_unknown_cluster_are_grey_and_unnamed():
    """A point whose cluster is not listed gets slot 0 and no name."""
    found = _found()
    found["points"][0]["cluster"] = 99
    p = cmv._points(found, {}, None)[0]
    assert (p.slot, p.name) == (0, "")


def test_points_tie_on_first_by_index():
    """Points with the same first study rank in list order."""
    found = _found()
    found["points"] = [_point(A, 0, i, "positive", 3, 0.1, 0.1, "x") for i in range(3)]
    assert [p.order for p in cmv._points(found, {}, None)] == [0, 1, 2]


@pytest.mark.parametrize(("text", "want"), [
    ("Reads code. More.", "Reads code."),
    ("  Wow! Yes.", "Wow!"),
    ("Why? Then", "Why?"),
    ("v1.5 is here. Next.", "v1.5 is here."),
    ("Line one\ncontinues. Next.", "Line one continues."),
    ("No end", "No end"),
    ("Ends.", "Ends."),
    ("a  b   c", "a b c"),
])  # fmt: skip
def test_why_takes_the_first_sentence(text, want):
    """The first sentence, with its spaces folded."""
    assert cmv._why(_standing("VERIFIED", text)) == want


def test_why_is_empty_with_no_standing_or_readings():
    """No standing, or no readings, gives no line."""
    assert cmv._why(None) == ""
    assert cmv._why(_standing("VERIFIED", readings=())) == ""


def test_why_keeps_a_line_of_the_limit():
    """A line of exactly WHY_CHARS stays whole."""
    line = "a" * (WHY_CHARS - 1) + "."
    assert cmv._why(_standing("VERIFIED", line)) == line


def test_why_cut_uses_the_last_space():
    """A long line cuts at the last space in its first WHY_CHARS - 1 characters."""
    line = "x" * 137 + " yz tail."
    assert cmv._why(_standing("VERIFIED", line)) == "x" * 137 + "…"
    line = "x" * 136 + " y zzz."
    assert cmv._why(_standing("VERIFIED", line)) == "x" * 136 + " y…"
    line = "x" * 136 + " y" + "z" * 9 + "."
    assert cmv._why(_standing("VERIFIED", line)) == "x" * 136 + "…"
    line = "x" * 140 + "."
    assert cmv._why(_standing("VERIFIED", line)) == "x" * 139 + "…"


def test_outlines_spy(monkeypatch):
    """Each region with an outline, biggest first, with its slot and id."""
    calls = []

    def outline(points):
        calls.append(points)
        return "" if len(points) < 3 else f"P{len(points)}"

    monkeypatch.setattr(cmv, "region_outline", outline)
    found = _found()
    points = cmv._points(found, {}, None)
    order, number, slot, _ = cmv._regions(found)
    got = cmv._outlines(points, order, number, slot)
    assert got == [(1, 1, "P3", 3), (2, 0, "P3", 5)]
    assert calls == [[(24.0, 24.0), (696.0, 456.0), (360.0, 240.0)],
                     [(192.0, 132.0), (528.0, 348.0), (360.0, 456.0)],
                     [(192.0, 348.0)]]  # fmt: skip


def test_badges_spy(monkeypatch):
    """Badges sit at each region's mean point, and place_badges gets the map's size."""
    calls = []

    def place(centres, blocked, width, height):
        calls.append((blocked, width, height))
        return centres

    monkeypatch.setattr(cmv, "place_badges", place)
    found = _found()
    found["clusters"].append({"id": 8, "size": 0, "name": "none", "verified": True})
    points = cmv._points(found, {}, None)
    order, number, slot, _ = cmv._regions(found)
    got = cmv._badges(points, order, number, slot)
    assert calls == [([], WIDTH, HEIGHT)]
    assert [(b.number, b.name, b.slot, b.size, b.x, b.y) for b in got] == [
        (1, "mid", 1, 3, 360.0, 240.0),
        (2, GREY, 0, 3, 360.0, 312.0),
        (3, "small", 2, 1, 192.0, 348.0),
    ]


def test_lines_pairs_only_two_pole_pages():
    """Only a page with exactly two points makes a line."""
    p = [MapPoint(0, 0, h, "l", "s", 0) for h in ("a", "a", "b", "c", "c", "c")]
    assert cmv._lines(p) == [(p[0], p[1])]


def test_map_view_exact(monkeypatch):
    """Model A's page: others first, own count, lines, counts and size."""
    monkeypatch.setattr(cmv, "region_outline", lambda pts: f"P{len(pts)}")
    monkeypatch.setattr(cmv, "place_badges", lambda c, b, w, h: c)
    a, _ = _models()
    found = _found()
    view = map_view(a, found)
    points = cmv._points(found, cmv._standings([a]), A)
    own = [p for p in points if p.own]
    assert view["points"] == [p for p in points if not p.own] + own
    assert view["own"] == 4
    assert view["lines"] == [(own[0], own[1])]
    assert view["counts"] == {1: 3, 3: 1}
    assert view["regions"] == [(1, 1, "P3", 3), (2, 0, "P3", 5), (3, 2, "P1", 0)]
    assert [b.number for b in view["badges"]] == [1, 2, 3]
    assert view["found"] is found
    assert view["size"] == (720, 480)
    assert set(view) == {"points", "own", "lines", "badges", "regions", "counts", "found",
                         "size"}  # fmt: skip


def test_map_view_none_cases():
    """No map, no points, or no own pole gives None."""
    a, _ = _models()
    assert map_view(a, None) is None
    assert map_view(a, {"points": []}) is None
    found = _found()
    found["points"] = [p for p in found["points"] if p["model"] == B]
    assert map_view(a, found) is None


def test_atlas_view_exact(monkeypatch):
    """The atlas: points by first study, a shape per model and a coverage row each."""
    monkeypatch.setattr(cmv, "region_outline", lambda pts: f"P{len(pts)}")
    monkeypatch.setattr(cmv, "place_badges", lambda c, b, w, h: c)
    a, b = _models()
    found = _found()
    found["models"] = [A, B, "c", "d", "e"]
    view = atlas_view([a, b], found)
    assert [p.order for p in view["points"]] == list(range(7))
    assert [p.label for p in view["points"]][:2] == ["L4/N9+", "L6/N6+"]
    assert view["shape"] == {A: "circle", B: "square", "c": "triangle", "d": "diamond",
                             "e": "circle"}  # fmt: skip
    empty = {"poles": 0, "coverage": 0.0, "regions": {}}
    assert view["rows"][0] == {
        "model": A,
        "shape": "circle",
        "by_number": {1: 2, 3: 1},
        "poles": 4,
        "coverage": 0.5,
        "regions": {"3": 2, "0": 1},
    }
    assert view["rows"][1] == {"model": B, "shape": "square", "by_number": {}, **empty}
    assert len(view["rows"]) == 5
    assert view["pairs"] == [[A, B, 0.25]]
    assert view["regions"] == [(1, 1, "P3", 3), (2, 0, "P3", 5), (3, 2, "P1", 0)]
    assert [b.number for b in view["badges"]] == [1, 2, 3]
    assert view["found"] is found
    assert view["size"] == (720, 480)
    assert all(p.own for p in view["points"])


def test_atlas_view_with_no_coverage():
    """No coverage gives empty rows and no pairs."""
    found = _found()
    del found["coverage"]
    view = atlas_view([], found)
    assert view["pairs"] == []
    assert view["rows"][0] == {"model": A, "shape": "circle", "by_number": {}, "poles": 0,
                               "coverage": 0.0, "regions": {}}  # fmt: skip


def test_atlas_view_row_with_no_regions():
    """A coverage row with no regions key has an empty by_number."""
    found = _found()
    found["coverage"] = {"models": {A: {"poles": 1, "coverage": 0.1}}}
    view = atlas_view([], found)
    assert view["rows"][0] == {"model": A, "shape": "circle", "by_number": {}, "poles": 1,
                               "coverage": 0.1}  # fmt: skip


def test_atlas_view_none_cases():
    """No map or no points gives None."""
    assert atlas_view([], None) is None
    assert atlas_view([], {"points": []}) is None
