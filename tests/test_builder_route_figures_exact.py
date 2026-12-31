"""Exact outputs of the route figures and the 3D route data, from fake records (#6491)."""

from types import SimpleNamespace as NS

from openinterpretability.builder.figures import route_figures
from openinterpretability.builder.figures.route_figures import answer_figures, route3d, route_figure
from openinterpretability.core.records.answer_records import LayerView, RouteReading, RouteSpace

ROUTE = ["L0/N1+", "L0/H2", "L2/N3-"]
CLAIM = NS(answer=" Paris ", route=ROUTE, roles={"L0/N1+": "reads"}, prompt="The capital of")
HEAD = (
    '<text x="20.0" y="50.0" class="sub">Squares are heads, circles are neuron poles. '
    "Size is strength against the original.</text>",
    '<text x="20.0" y="68.0" class="sub">Edge width is weight, and a dashed edge pushes '
    "the answer down.</text>",
    '<defs><pattern id="hatch" patternUnits="userSpaceOnUse" width="5" height="5" '
    'patternTransform="rotate(45)"><path d="M0 0V5" class="hatchline"/></pattern></defs>',
)
MOTION = (
    "@keyframes rl0{0%{opacity:0}10.0%{opacity:1}100%{opacity:1}}"
    ".rl0{animation:rl0 9s step-end infinite;opacity:1}"
    "@keyframes rl1{0%{opacity:0}45.0%{opacity:1}100%{opacity:1}}"
    ".rl1{animation:rl1 9s step-end infinite;opacity:1}"
    "@keyframes ranswer{0%{opacity:0}88.0%{opacity:1}100%{opacity:1}}"
    ".ranswer{animation:ranswer 9s step-end infinite;opacity:1}"
)


def _original(**more) -> RouteReading:
    return RouteReading(
        tokens=["The", " capital", " of"], top=" Paris", answer_log_prob=-0.5,
        route_share=0.75,
        strength={"L0/N1+": [0.0, 2.0, 1.0], "L0/H2": [0.0, 0.5, 4.0],
                  "L2/N3-": [0.0, 1.0, 1.0]},
        attribution={"L0/N1+": 0.5, "L0/H2": 0.1, "L2/N3-": -2.0},
        edges=[{"source": "L0/N1+", "target": "L2/N3-", "weight": 1.0},
               {"source": "L0/H2", "target": "L2/N3-", "weight": -0.19}],
        **more,
    )  # fmt: skip


def _other(**more) -> RouteReading:
    return RouteReading(
        tokens=["A", " very", " long", " prompt", " about", " the", " capital city of Italy"],
        top=" Rome", answer_log_prob=-3.25, route_share=None,
        strength={"L0/N1+": [0.0, 1.0, 9.0, 0.0, 0.0, 0.0, 0.0], "L0/H2": [0.0, 0.0],
                  "L9/N9+": [5.0, 5.0]},
        attribution={"L0/N1+": 0.2, "L2/N3-": 0.4},
        edges=[{"source": "L0/H2", "target": "L2/N3-", "weight": -0.2},
               {"source": "L5/N5+", "target": "L2/N3-", "weight": 0.4}],
        **more,
    )  # fmt: skip


def _body(svg: str) -> list[str]:
    return svg.split("</style>\n")[1].splitlines()


def _motion(svg: str) -> str:
    return svg.split(".oncell{fill:#ffffff;font-size:11px}")[1].split("</style>")[0]


def test_the_original_route_is_drawn_mark_by_mark():
    reading = _original()
    drawn = route_figure("route-0", CLAIM, reading, reading)
    assert drawn.name == "route-0"
    assert drawn.title == "The claim's route on the prompt 'The capital of'"
    assert drawn.alt == (
        "The claim's route on the prompt 'The capital of'. The tokens are on the left, the "
        "route's 3 units in columns by layer, and the model's answer, ' Paris', on the right."
    )
    assert drawn.table == [
        ["unit", "role", "peak strength", "on the original", "attribution"],
        ["L0/N1+", "reads", "2.000", "2.000", "0.500"],
        ["L0/H2", "", "4.000", "4.000", "0.100"],
        ["L2/N3-", "", "1.000", "1.000", "−2.000"],
    ]
    assert _motion(drawn.svg) == MOTION
    assert drawn.static is not None and "*{animation:none!important}</style>" in drawn.static
    assert _body(drawn.svg) == [
        '<rect class="bg" width="760" height="360" rx="10"/>',
        '<text x="20.0" y="30.0" class="title">The route on “The capital of”: the answer '
        "stays</text>",
        *HEAD,
        '<text x="16.0" y="160.0" class="small">The</text>',
        '<rect class="fhatch outline" x="84" y="151.0" width="0.0" height="10"/>',
        '<text x="16.0" y="210.0" class="small"> capital</text>',
        '<rect class="fhatch outline" x="84" y="201.0" width="23.3" height="10"/>',
        '<text x="16.0" y="260.0" class="small"> of</text>',
        '<rect class="fhatch outline" x="84" y="251.0" width="40.0" height="10"/>',
        '<text x="296.7" y="320.0" class="small" text-anchor="middle">L0</text>',
        '<g class="rl0">',
        '<circle class="fc1" cx="296.7" cy="172.7" r="7.0"/>',
        '<text x="305.7" y="163.7" class="small">N1+</text>',
        "</g>",
        '<g class="rl0">',
        '<rect class="outline" x="289.7" y="232.3" width="14.0" height="14.0"/>',
        '<text x="305.7" y="230.3" class="small">H2</text>',
        "</g>",
        '<text x="463.3" y="320.0" class="small" text-anchor="middle">L2</text>',
        '<g class="rl1">',
        '<circle class="fc1" cx="463.3" cy="206.0" r="7.0"/>',
        '<text x="472.3" y="197.0" class="small">N3-</text>',
        "</g>",
        '<path class="edge rl0" stroke-width="2.2" d="M109.3 206.0L296.7 172.7"/>',
        '<path class="edge rl0" stroke-width="1.6" d="M296.7 172.7L650.0 206.0"/>',
        '<path class="edge rl0" stroke-width="2.2" d="M126.0 256.0L296.7 239.3"/>',
        '<path class="edge rl1" stroke-width="2.6" d="M296.7 172.7L463.3 206.0"/>',
        '<path class="edge dashed rl1" stroke-width="4.6" d="M463.3 206.0L650.0 206.0"/>',
        '<g class="ranswer">',
        '<text x="658.0" y="202.0" class="head"> Paris</text>',
        '<text x="658.0" y="218.0" class="small">log p(Paris) -0.50</text>',
        "</g>",
        "</svg>",
    ]


def test_a_changed_answer_on_a_long_prompt_is_scaled_against_the_original():
    drawn = route_figure("route-1", CLAIM, _other(), _original())
    assert drawn.table[1:] == [
        ["L0/N1+", "reads", "9.000", "2.000", "0.200"],
        ["L0/H2", "", "0.000", "4.000", "0.000"],
        ["L2/N3-", "", "0.000", "1.000", "0.400"],
    ]
    assert _body(drawn.svg) == [
        '<rect class="bg" width="760" height="398" rx="10"/>',
        '<text x="20.0" y="30.0" class="title">The route on “A very long prompt about the '
        "capital city of It…”: the model answers &#x27; Rome&#x27;</text>",
        *HEAD,
        '<text x="16.0" y="139.8" class="small">A</text>',
        '<rect class="fhatch outline" x="84" y="130.8" width="33.3" height="10"/>',
        '<text x="16.0" y="169.5" class="small"> very</text>',
        '<rect class="fhatch outline" x="84" y="160.5" width="40.0" height="10"/>',
        '<text x="16.0" y="199.2" class="small"> long</text>',
        '<rect class="fhatch outline" x="84" y="190.2" width="60.0" height="10"/>',
        '<text x="16.0" y="229.0" class="small"> prompt</text>',
        '<rect class="fhatch outline" x="84" y="220.0" width="0.0" height="10"/>',
        '<text x="16.0" y="258.8" class="small"> about</text>',
        '<rect class="fhatch outline" x="84" y="249.8" width="0.0" height="10"/>',
        '<text x="16.0" y="288.5" class="small"> the</text>',
        '<rect class="fhatch outline" x="84" y="279.5" width="0.0" height="10"/>',
        '<text x="16.0" y="318.2" class="small"> capital city </text>',
        '<rect class="fhatch outline" x="84" y="309.2" width="0.0" height="10"/>',
        '<text x="296.7" y="358.0" class="small" text-anchor="middle">L0</text>',
        '<g class="rl0">',
        '<circle class="fc1" cx="296.7" cy="185.3" r="12.0"/>',
        '<text x="310.7" y="171.3" class="small">N1+</text>',
        "</g>",
        '<g class="rl0">',
        '<rect class="outline" x="294.7" y="262.7" width="4.0" height="4.0"/>',
        '<text x="300.7" y="260.7" class="small">H2</text>',
        "</g>",
        '<text x="463.3" y="358.0" class="small" text-anchor="middle">L2</text>',
        '<g class="rl1">',
        '<circle class="fc1" cx="463.3" cy="225.0" r="2.0"/>',
        '<text x="467.3" y="221.0" class="small">N3-</text>',
        "</g>",
        '<path class="edge rl0" stroke-width="2.2" d="M146.0 195.2L296.7 185.3"/>',
        '<path class="edge rl0" stroke-width="2.6" d="M296.7 185.3L650.0 225.0"/>',
        '<path class="edge dashed rl1" stroke-width="2.6" d="M296.7 264.7L463.3 225.0"/>',
        '<path class="edge rl1" stroke-width="4.6" d="M463.3 225.0L650.0 225.0"/>',
        '<g class="ranswer">',
        '<text x="658.0" y="221.0" class="head"> Rome</text>',
        '<text x="658.0" y="237.0" class="small">log p(Paris) -3.25</text>',
        "</g>",
        "</svg>",
    ]


def _record(readings: dict, route_space=None) -> NS:
    claim = NS(**vars(CLAIM), counterfactuals=[NS(prompt="cf", expect="changed")])
    measures = NS(readings=readings, controls={"cf": True}, probes={"probe": False},
                  route_space=route_space)  # fmt: skip
    return NS(claim=claim, verdict=NS(measures=measures),
              probes=NS(prompts=[NS(prompt="probe", expect="kept")]))  # fmt: skip


def test_answer_figures_draw_the_original_first_and_none_without_it():
    original = _original()
    readings = {"cf": _other(), "The capital of": original, "probe": original}
    drawn = answer_figures(_record(readings))
    assert [(p, d.name) for p, d in drawn] == [
        ("The capital of", "route-0"),
        ("cf", "route-1"),
        ("probe", "route-2"),
    ]
    assert drawn[1][1].svg == route_figure("route-1", CLAIM, _other(), original).svg
    assert drawn[0][1].table[1][2] == "2.000"
    assert answer_figures(_record({"cf": original})) == []
    assert route3d(_record({"cf": original})) is None


def test_ordered_puts_the_original_first_and_keeps_the_rest_in_order():
    readings = {"b": 1, "a": 2, "The capital of": 3, "c": 4}
    assert route_figures._ordered(readings, CLAIM) == [
        ("The capital of", 3),
        ("b", 1),
        ("a", 2),
        ("c", 4),
    ]


def _view(n: float) -> LayerView:
    return LayerView(lens=[{"x": n}], spectrum=[[[n]]], space=[[[n, n, n]]],
                     route_place=[[[n, 0.0, 0.0]]])  # fmt: skip


def _view_dump(n: float) -> dict:
    return {"lens": [{"x": n}], "spectrum": [[[n]]], "space": [[[n, n, n]]],
            "route_place": [[[n, 0.0, 0.0]]]}  # fmt: skip


def test_route3d_gives_every_unit_and_prompt_exactly():
    original = _original(
        lens=[{" Paris": -0.5, " Rome": -2.0}, {" Paris": -0.1}],
        spectrum=[[[1.0, 2.0]]],
        space=[[[0.0, 1.0, 2.0]]],
        route_place=[[[3.0, 4.0, 5.0]]],
        route_off=_view(1.0),
        unit_off={"L0/N1+": _view(2.0)},
    )
    space = RouteSpace(cloud=[[[1.0, 2.0, 3.0]]], arrows={"L0/N1+": [[0.0, 0.0, 1.0]]})
    data = route3d(_record({"cf": _other(), "The capital of": original, "probe": _other()},
                           space))  # fmt: skip
    assert data["answer"] == " Paris "
    assert data["units"] == [
        {"unit": "L0/N1+", "layer": 0, "head": False, "role": "reads"},
        {"unit": "L0/H2", "layer": 0, "head": True, "role": ""},
        {"unit": "L2/N3-", "layer": 2, "head": False, "role": ""},
    ]
    assert data["route_space"] == {"cloud": [[[1.0, 2.0, 3.0]]],
                                   "arrows": {"L0/N1+": [[0.0, 0.0, 1.0]]}}  # fmt: skip
    assert data["candidates"] == [" Paris", " Rome"]
    first, cf, probe = data["prompts"]
    assert first == {
        "prompt": "The capital of",
        "tokens": ["The", " capital", " of"],
        "top": " Paris",
        "lp": -0.5,
        "share": 0.75,
        "expect": "original",
        "by": "original",
        "ok": None,
        "scale": {"L0/N1+": 1.0, "L0/H2": 1.0, "L2/N3-": 1.0},
        "strength": original.strength,
        "attribution": original.attribution,
        "edges": original.edges,
        "lens": original.lens,
        "spectrum": [[[1.0, 2.0]]],
        "space": [[[0.0, 1.0, 2.0]]],
        "route_place": [[[3.0, 4.0, 5.0]]],
        "route_off": _view_dump(1.0),
        "unit_off": {"L0/N1+": _view_dump(2.0)},
    }
    other = _other()
    assert cf == {
        "prompt": "cf",
        "tokens": other.tokens,
        "top": " Rome",
        "lp": -3.25,
        "share": None,
        "expect": "changed",
        "by": "proposer",
        "ok": True,
        "scale": {"L0/N1+": 2.0, "L0/H2": 0.0, "L2/N3-": 0.0},
        "strength": other.strength,
        "attribution": other.attribution,
        "edges": other.edges,
        "lens": [],
        "spectrum": [],
        "space": [],
        "route_place": [],
        "route_off": None,
        "unit_off": {},
    }
    assert (probe["prompt"], probe["expect"], probe["by"], probe["ok"]) == (
        "probe",
        "kept",
        "reviewer",
        False,
    )


def test_route3d_without_a_lens_or_route_space_gives_empty_values():
    data = route3d(_record({"The capital of": _original()}))
    assert data["candidates"] == []
    assert data["route_space"] is None
    assert [p["prompt"] for p in data["prompts"]] == ["The capital of"]
    assert set(data) == {"answer", "units", "prompts", "route_space", "candidates"}


def _reading(tokens: list[str], strength: dict, attribution=None, edges=None) -> RouteReading:
    return RouteReading(
        tokens=tokens, top=" x", answer_log_prob=-1.0, route_share=None, strength=strength,
        attribution=attribution or {}, edges=edges or [],
    )  # fmt: skip


def _lines(svg: str, part: str) -> list[str]:
    return [line for line in svg.splitlines() if part in line]


def test_edges_at_the_threshold_are_drawn_and_a_peak_past_the_tokens_is_not():
    claim = NS(answer=" x", route=["L0/N1+", "L0/N2+", "L1/N3+"], roles={})
    reading = _reading(
        ["a", "b"],
        {"L0/N1+": [0.0, 0.5], "L0/N2+": [0.0, 0.0, 3.0], "L1/N3+": [0.0, 0.0]},
        {"L0/N1+": 0.2, "L1/N3+": 2.0},
        [{"source": "L0/N2+", "target": "L1/N3+", "weight": 0.2}],
    )
    drawn = route_figure("r", claim, reading, reading)
    assert _lines(drawn.svg, '<path class="edge') == [
        '<path class="edge rl0" stroke-width="2.2" d="M126.0 239.3L296.7 172.7"/>',
        '<path class="edge rl0" stroke-width="1.0" d="M296.7 172.7L650.0 206.0"/>',
        '<path class="edge rl1" stroke-width="1.0" d="M296.7 239.3L463.3 206.0"/>',
        '<path class="edge rl1" stroke-width="4.6" d="M463.3 206.0L650.0 206.0"/>',
    ]


def test_a_unit_absent_from_the_original_is_scaled_against_one():
    claim = NS(answer=" x", route=["L0/N1+"], roles={})
    drawn = route_figure("r", claim, _reading(["x" * 40, "y" * 8], {"L0/N1+": [0.0, 1.5]}),
                         _reading(["z"], {}))  # fmt: skip
    assert _lines(drawn.svg, 'class="title"') == [
        '<text x="20.0" y="30.0" class="title">The route on “'
        + "x" * 40
        + "y" * 8
        + "”: the answer stays</text>"
    ]
    assert _lines(drawn.svg, "fhatch outline") == [
        '<rect class="fhatch outline" x="84" y="167.7" width="0.0" height="10"/>',
        '<rect class="fhatch outline" x="84" y="234.3" width="60.0" height="10"/>',
    ]
    assert _lines(drawn.svg, "<circle") == ['<circle class="fc1" cx="380.0" cy="206.0" r="9.5"/>']


def test_a_tall_column_sets_the_height_and_unequal_rows_are_cut_short():
    claim = NS(answer=" x", route=[f"L1/N{i}+" for i in range(10, 17)], roles={})
    reading = _reading(["a"], {"L1/N10+": [1.0, 2.0], "L1/N11+": [1.0]})
    drawn = route_figure("r", claim, reading, reading)
    assert _lines(drawn.svg, 'class="bg"') == [
        '<rect class="bg" width="760" height="398" rx="10"/>'
    ]
    assert _lines(drawn.svg, "fhatch outline") == [
        '<rect class="fhatch outline" x="84" y="220.0" width="40.0" height="10"/>'
    ]
