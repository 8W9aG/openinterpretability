"""Exact outputs of the figures in openinterpretability/builder/explanation_figures.py (#6491).

Each test checks coordinates, styles, CSS animation rules, titles, alt text and tables,
so a changed number or string fails.
"""

from openinterpretability.builder import explanation_figures as ef
from openinterpretability.core.records.explanation_records import (
    ExplainRun,
    ExplanationFigures,
    FigureUnit,
)


def _split_svg(svg: str) -> tuple[str, str, str]:
    viewbox = svg.split('viewBox="', 1)[1].split('"', 1)[0]
    head, _, body = svg.partition("</style>\n")
    extra_css = head.split(ef.EXTRA, 1)[1]
    return viewbox, extra_css, body


def _rich_data(groups=None):
    units = [
        FigureUnit(
            label="L5/H1",
            layer=5,
            kind="head",
            attribution=-1.0,
            status="NEEDS_REVISION",
            explained=False,
            blocked=True,
        ),
        FigureUnit(
            label="L1/N2+",
            layer=1,
            kind="pole",
            attribution=2.0,
            status="VERIFIED",
            explained=True,
        ),
        FigureUnit(
            label="L3/N9-",
            layer=3,
            kind="pole",
            attribution=0.5,
            status="REJECTED",
            explained=False,
            blocked=False,
        ),
    ]
    return ExplanationFigures(
        tokens=["a", " b"],
        logit=10.0,
        units=units,
        net=2.5,
        edges=[
            {"source": "L1/N2+", "target": "L3/N9-", "weight": 0.5},
            {"source": "L3/N9-", "target": "L5/H1", "weight": -0.4},
            {"source": "MISSING", "target": "L5/H1", "weight": 1.0},
            {"source": "L1/N2+", "target": "MISSING", "weight": 1.0},
        ],
        coverage=0.3,
        random_draws=[0.01, -0.02],
        reading={"L1/N2+": [0.0, 2.0]},
        ablation=[
            {"token": " x", "before": 0.5, "after": 0.1},
            {"token": " y", "before": 0.2, "after": 0.6},
        ],
        groups=(
            [
                {
                    "name": "C4",
                    "kind": "circuit",
                    "status": "VERIFIED",
                    "members": ["L1/N2+", "L3/N9-"],
                },
                {"name": "H2", "kind": "hub", "status": "REJECTED", "members": ["L5/H1"]},
            ]
            if groups is None
            else groups
        ),
    )


def test_figure_and_finish_build_svg_title_and_static_copy():
    fig = ef._figure("Title", "Sub", "First sentence. Second sentence.")
    assert fig.marks[-1] == ef.DEFS
    assert fig.motion == ef.EXTRA

    still = ef._finish("still", fig, [["a"]], moves=False)
    assert (still.name, still.title, still.alt, still.table, still.static) == (
        "still",
        "First sentence",
        "First sentence. Second sentence.",
        [["a"]],
        None,
    )
    assert _split_svg(still.svg)[1] == ""

    moving = ef._finish("moving", fig, [["b"]], moves=True)
    assert moving.name == "moving"
    assert moving.title == "First sentence"
    assert moving.static is not None
    assert _split_svg(moving.svg)[1] == ""
    assert _split_svg(moving.static)[1] == ef.STATIC


def test_marker_edge_key_cell_and_kind_exact_marks():
    fig = ef._figure("T", "S", "A.")
    ef._marker(fig, 10.0, 20.0, "VERIFIED")
    ef._marker(fig, 10.0, 20.0, "VERIFIED", "fc2")
    ef._marker(fig, 10.0, 20.0, "NEEDS_REVISION")
    ef._marker(fig, 10.0, 20.0, "REJECTED")
    ef._marker(fig, 10.0, 20.0, "other")
    assert fig.marks[3:] == [
        '<circle class="fc1" cx="10.0" cy="20.0" r="5"/>',
        '<circle class="fc2" cx="10.0" cy="20.0" r="5"/>',
        '<path class="fc1" d="M10.0 14.0L15.5 24.0L4.5 24.0Z"/>',
        '<rect class="outline" x="6.0" y="16.0" width="8" height="8"/>',
        '<circle class="fneutral" cx="10.0" cy="20.0" r="2.5"/>',
    ]

    fig_e = ef._figure("T", "S", "A.")
    ef._edge(fig_e, (1.23, 2.34), (3.45, 4.56), 0.5, "c0")
    ef._edge(fig_e, (1.0, 2.0), (3.0, 4.0), -1.5, "c1")
    ef._edge(fig_e, (1.0, 2.0), (3.0, 4.0), 0.0, "c2")
    assert fig_e.marks[3:] == [
        '<path class="edge c0" stroke-width="2.6" d="M1.2 2.3L3.5 4.6"/>',
        '<path class="edge dashed c1" stroke-width="4.6" d="M1.0 2.0L3.0 4.0"/>',
        '<path class="edge c2" stroke-width="0.6" d="M1.0 2.0L3.0 4.0"/>',
    ]

    fig_k = ef._figure("T", "S", "A.")
    ef._key(fig_k, 100.0)
    assert fig_k.marks[3:] == [
        '<circle class="fc1" cx="25.0" cy="96.0" r="5"/>',
        '<text x="34.0" y="100.0" class="small">VERIFIED</text>',
        '<path class="fc1" d="M104.6 90.0L110.1 100.0L99.1 100.0Z"/>',
        '<text x="113.6" y="100.0" class="small">NEEDS REVISION</text>',
        '<rect class="outline" x="217.4" y="92.0" width="8" height="8"/>',
        '<text x="230.4" y="100.0" class="small">REJECTED</text>',
        '<circle class="fneutral" cx="301.0" cy="96.0" r="2.5"/>',
        '<text x="310.0" y="100.0" class="small">other</text>',
    ]

    fig_c = ef._figure("T", "S", "A.")
    ef._cell(fig_c, 10.0, 20.0, 40.0, 1.1, 2.0)
    ef._cell(fig_c, 50.0, 20.0, 40.0, 1.12, 2.0)
    assert fig_c.marks[3:] == [
        '<path class="fc1 cell" fill-opacity="0.52" '
        'd="M10.0 20.0L50.0 20.0L50.0 40.0L10.0 40.0Z"/>',
        '<text x="30.0" y="34.0" class="small" text-anchor="middle">1.1</text>',
        '<path class="fc1 cell" fill-opacity="0.53" '
        'd="M50.0 20.0L90.0 20.0L90.0 40.0L50.0 40.0Z"/>',
        '<text x="70.0" y="34.0" class="oncell" text-anchor="middle">1.1</text>',
    ]


def test_places_grows_height_beyond_220_for_tall_column():
    tall_units = [
        FigureUnit(
            label=f"L2/N{i}+",
            layer=2,
            kind="pole",
            attribution=0.1,
            status="VERIFIED",
            explained=True,
        )
        for i in range(9)
    ]
    data = _rich_data().model_copy(update={"units": tall_units})
    layers, pos, top, height = ef._places(data, 80.0)
    assert (layers, top, height) == ([2], 80.0, 234)
    assert pos["L2/N0+"] == (385.0, 80.0 + 234 / 10)
    assert pos["L2/N8+"] == (385.0, 80.0 + 9 * 234 / 10)


def test_graph_exact_svg_table_and_40_edge_limit():
    drawn = ef.graph(_rich_data())
    assert drawn.name == "graph"
    assert drawn.title == "Attribution graph"
    assert drawn.alt == (
        "Attribution graph. The prompt's tokens on the left, the top units in columns "
        "by layer, and the traced edges between them, to the answer on the right."
    )
    assert drawn.table == [
        ["from", "to", "weight"],
        ["L1/N2+", "L3/N9-", "0.500"],
        ["L3/N9-", "L5/H1", "−0.400"],
        ["MISSING", "L5/H1", "1.000"],
        ["L1/N2+", "MISSING", "1.000"],
    ]
    assert drawn.static is not None and ef.STATIC in drawn.static
    viewbox, extra_css, body = _split_svg(drawn.svg)
    assert viewbox == "0 0 760 388"
    assert extra_css == (
        "@keyframes layer0{0%{opacity:0}0.0%{opacity:1}100%{opacity:1}}"
        ".layer0{animation:layer0 9s step-end infinite;opacity:1}"
        "@keyframes layer1{0%{opacity:0}26.7%{opacity:1}100%{opacity:1}}"
        ".layer1{animation:layer1 9s step-end infinite;opacity:1}"
        "@keyframes layer2{0%{opacity:0}53.3%{opacity:1}100%{opacity:1}}"
        ".layer2{animation:layer2 9s step-end infinite;opacity:1}"
    )
    assert body == (
        '<rect class="bg" width="760" height="388" rx="10"/>\n'
        '<text x="20.0" y="30.0" class="title">How the answer is built, layer by layer</text>\n'
        '<text x="20.0" y="50.0" class="sub">Top units by layer. Edge width is weight; '
        "a dashed edge pushes the answer down.</text>\n"
        f"{ef.DEFS}\n"
        '<text x="20.0" y="157.3" class="small">a</text>\n'
        '<text x="20.0" y="230.7" class="small"> b</text>\n'
        '<text x="740.0" y="198.0" class="head" text-anchor="end">answer</text>\n'
        '<path class="edge layer0" stroke-width="4.6" d="M252.5 194.0L670.0 194.0"/>\n'
        '<g class="layer0">\n'
        '<circle class="fc1" cx="252.5" cy="194.0" r="5"/>\n'
        '<text x="252.5" y="185.0" class="small" text-anchor="middle">N2+</text>\n'
        "</g>\n"
        '<text x="252.5" y="318.0" class="small" text-anchor="middle">L1</text>\n'
        '<path class="edge layer1" stroke-width="1.6" d="M252.5 194.0L385.0 194.0"/>\n'
        '<path class="edge layer1" stroke-width="1.6" d="M385.0 194.0L670.0 194.0"/>\n'
        '<g class="layer1">\n'
        '<rect class="outline" x="381.0" y="190.0" width="8" height="8"/>\n'
        '<text x="385.0" y="211.0" class="small" text-anchor="middle">N9-</text>\n'
        "</g>\n"
        '<text x="385.0" y="318.0" class="small" text-anchor="middle">L3</text>\n'
        '<path class="edge dashed layer2" stroke-width="1.4" d="M385.0 194.0L517.5 194.0"/>\n'
        '<path class="edge dashed layer2" stroke-width="2.6" d="M517.5 194.0L670.0 194.0"/>\n'
        '<g class="layer2">\n'
        '<path class="fc1" d="M517.5 188.0L523.0 198.0L512.0 198.0Z"/>\n'
        '<text x="517.5" y="185.0" class="small" text-anchor="middle">H1</text>\n'
        "</g>\n"
        '<text x="517.5" y="318.0" class="small" text-anchor="middle">L5</text>\n'
        '<circle class="fc1" cx="25.0" cy="330.0" r="5"/>\n'
        '<text x="34.0" y="334.0" class="small">VERIFIED</text>\n'
        '<path class="fc1" d="M104.6 324.0L110.1 334.0L99.1 334.0Z"/>\n'
        '<text x="113.6" y="334.0" class="small">NEEDS REVISION</text>\n'
        '<rect class="outline" x="217.4" y="326.0" width="8" height="8"/>\n'
        '<text x="230.4" y="334.0" class="small">REJECTED</text>\n'
        '<circle class="fneutral" cx="301.0" cy="330.0" r="2.5"/>\n'
        '<text x="310.0" y="334.0" class="small">other</text>\n'
        "</svg>\n"
    )

    # Tiny weights use the 1e-9 peak floor, and edges beyond 40 are omitted from SVG and table.
    tiny = _rich_data().model_copy(
        update={
            "units": [
                FigureUnit(
                    label="L1/N1+",
                    layer=1,
                    kind="pole",
                    attribution=5e-10,
                    status="VERIFIED",
                    explained=True,
                ),
                FigureUnit(
                    label="L2/N2+",
                    layer=2,
                    kind="pole",
                    attribution=0.0,
                    status="VERIFIED",
                    explained=True,
                ),
            ],
            "edges": [{"source": "L1/N1+", "target": "L2/N2+", "weight": 0.0}] * 40
            + [{"source": "L1/N1+", "target": "L2/N2+", "weight": 5e-10}],
        }
    )
    capped = ef.graph(tiny, "tok")
    assert len(capped.table) == 41
    assert 'stroke-width="2.6" d="M296.7 194.0L670.0 194.0"' in capped.svg
    assert capped.svg.count('d="M296.7 194.0L473.3 194.0"') == 40
    assert ">tok</text>" in capped.svg


def test_waterfall_exact_svg_and_table():
    drawn = ef.waterfall(_rich_data())
    assert drawn.name == "waterfall"
    assert drawn.title == "Attribution waterfall"
    assert drawn.alt == (
        "Attribution waterfall. Each bar adds one unit's attribution, in rank order, "
        "from the logit with every unit at its mean to the answer's logit."
    )
    assert drawn.static is None
    assert drawn.table == [
        ["unit", "attribution", "kind"],
        ["L5/H1", "−1.000", "blocked"],
        ["L1/N2+", "2.000", "explained"],
        ["L3/N9-", "0.500", "unstudied"],
        ["the rest", "1.000", "rest"],
    ]
    viewbox, extra_css, body = _split_svg(drawn.svg)
    assert (viewbox, extra_css) == ("0 0 760 196", "")
    assert body == (
        '<rect class="bg" width="760" height="196" rx="10"/>\n'
        '<text x="20.0" y="30.0" class="title">The answer&#x27;s logit, unit by unit</text>\n'
        '<text x="20.0" y="50.0" class="sub">Solid: explained · hatched: blocked · '
        "outline: unstudied. From the units&#x27; mean.</text>\n"
        f"{ef.DEFS}\n"
        '<rect class="fhatch" x="150.0" y="86.0" width="162.9" height="11.0" rx="1.5"/>\n'
        '<text x="142.0" y="95.0" class="small" text-anchor="end">L5/H1 · blocked</text>\n'
        '<rect class="fc1" x="150.0" y="102.0" width="325.7" height="11.0" rx="1.5"/>\n'
        '<text x="142.0" y="111.0" class="small" text-anchor="end">L1/N2+ · explained</text>\n'
        '<rect class="outline" x="475.7" y="118.0" width="81.4" height="11.0" rx="1.5"/>\n'
        '<text x="142.0" y="127.0" class="small" text-anchor="end">L3/N9- · unstudied</text>\n'
        '<rect class="fneutral" x="557.1" y="134.0" width="162.9" height="11.0" rx="1.5"/>\n'
        '<text x="142.0" y="143.0" class="small" text-anchor="end">the rest · rest</text>\n'
        '<path class="grid" d="M150.0 84.0L150.0 148.0"/>\n'
        '<text x="150.0" y="163.0" class="small" text-anchor="middle">6.5</text>\n'
        '<path class="grid" d="M312.9 84.0L312.9 148.0"/>\n'
        '<text x="312.9" y="163.0" class="small" text-anchor="middle">7.5</text>\n'
        '<path class="grid" d="M720.0 84.0L720.0 148.0"/>\n'
        '<text x="720.0" y="163.0" class="small" text-anchor="middle">10.0</text>\n'
        '<text x="435.0" y="179.0" class="small" text-anchor="middle">logit</text>\n'
        "</svg>\n"
    )


def test_coverage_and_shares_exact_svg_and_edge_cases():
    drawn = ef.coverage(_rich_data(), [0.1, 0.25, 0.5])
    assert drawn is not None
    assert drawn.name == "coverage"
    assert drawn.title == "Coverage against random units"
    assert drawn.alt == (
        "Coverage against random units. The share of the answer's log-probability that the "
        "explained units bring back, beside random sets of units of the same count."
    )
    assert drawn.static is not None and ef.STATIC in drawn.static
    assert drawn.table == [
        ["set", "coverage"],
        ["explained units", "30.00%"],
        ["random 1", "1.00%"],
        ["random 2", "-2.00%"],
        ["draw 1", "10.00%"],
        ["draw 2", "25.00%"],
        ["draw 3", "50.00%"],
    ]
    viewbox, extra_css, body = _split_svg(drawn.svg)
    assert viewbox == "0 0 760 362"
    assert extra_css == (
        "@keyframes found{0%{opacity:0}45.0%{opacity:1}100%{opacity:1}}"
        ".found{animation:found 9s step-end infinite;opacity:1}"
        "@keyframes step0{0%{opacity:0}0.0%{opacity:1}100%{opacity:1}}"
        ".step0{animation:step0 9s step-end infinite;opacity:1}"
        "@keyframes step1{0%{opacity:0}45.0%{opacity:1}100%{opacity:1}}"
        ".step1{animation:step1 9s step-end infinite;opacity:1}"
        "@keyframes step2{0%{opacity:0}90.0%{opacity:1}100%{opacity:1}}"
        ".step2{animation:step2 9s step-end infinite;opacity:1}"
    )
    assert body == (
        '<rect class="bg" width="760" height="362" rx="10"/>\n'
        '<text x="20.0" y="30.0" class="title">'
        "What the explained units bring back, against random ones</text>\n"
        '<text x="20.0" y="50.0" class="sub">Each hollow circle is a random set of the same '
        "count; the diamond is the explained units.</text>\n"
        f"{ef.DEFS}\n"
        '<circle class="open sneutral" cx="121.9" cy="114.0" r="5"/>\n'
        '<circle class="open sneutral" cx="60.0" cy="114.0" r="5"/>\n'
        '<path class="fc1 found" d="M720.0 106.0L728.0 114.0L720.0 122.0L712.0 114.0Z"/>\n'
        '<text x="720.0" y="102.0" class="small" text-anchor="middle">explained 30.0%</text>\n'
        '<path class="grid" d="M60.0 94.0L60.0 134.0"/>\n'
        '<text x="60.0" y="149.0" class="small" text-anchor="middle">−0.02</text>\n'
        '<path class="grid" d="M101.2 94.0L101.2 134.0"/>\n'
        '<text x="101.2" y="149.0" class="small" text-anchor="middle">0.00</text>\n'
        '<path class="grid" d="M720.0 94.0L720.0 134.0"/>\n'
        '<text x="720.0" y="149.0" class="small" text-anchor="middle">0.30</text>\n'
        '<text x="390.0" y="165.0" class="small" text-anchor="middle">'
        "coverage of the answer&#x27;s log-probability</text>\n"
        '<text x="60.0" y="186.0" class="head">'
        "The explained share before each draw of the run</text>\n"
        '<circle class="fc1 step0" cx="60.0" cy="290.0" r="3.5"/>\n'
        '<path class="line sc1 step1" d="M60.0 290.0L390.0 254.0"/>\n'
        '<circle class="fc1 step1" cx="390.0" cy="254.0" r="3.5"/>\n'
        '<path class="line sc1 step2" d="M390.0 254.0L720.0 194.0"/>\n'
        '<circle class="fc1 step2" cx="720.0" cy="194.0" r="3.5"/>\n'
        '<path class="grid" d="M60.0 314.0L720.0 314.0"/>\n'
        '<text x="53.0" y="318.0" class="small" text-anchor="end">0.000</text>\n'
        '<path class="grid" d="M60.0 194.0L720.0 194.0"/>\n'
        '<text x="53.0" y="198.0" class="small" text-anchor="end">0.500</text>\n'
        '<text x="390.0" y="345.0" class="small" text-anchor="middle">draw</text>\n'
        "</svg>\n"
    )

    # Low values keep the [0.0, 0.01] range, and one share keeps the 0.01 y-axis floor.
    low_data = _rich_data().model_copy(update={"coverage": 0.005, "random_draws": [0.002]})
    single = ef.coverage(low_data, [0.005])
    assert single is not None
    assert '<text x="60.0" y="149.0" class="small" text-anchor="middle">0.00</text>' in single.svg
    assert '<text x="720.0" y="149.0" class="small" text-anchor="middle">0.01</text>' in single.svg
    assert '<circle class="fc1 step0" cx="60.0" cy="254.0" r="3.5"/>' in single.svg
    assert "line sc1" not in single.svg

    # Positive values still anchor low at 0.0, and two shares span the full panel width.
    pos_data = _rich_data().model_copy(update={"coverage": 0.5, "random_draws": [0.2]})
    two = ef.coverage(pos_data, [0.1, 0.2])
    assert two is not None
    assert '<text x="60.0" y="149.0" class="small" text-anchor="middle">0.00</text>' in two.svg
    assert '<circle class="fc1 step1" cx="720.0" cy="194.0" r="3.5"/>' in two.svg
    assert "@keyframes step1{0%{opacity:0}90.0%{opacity:1}100%{opacity:1}}" in two.svg


def test_reading_exact_svg_table_truncation_and_narrow_cells():
    drawn = ef.reading(_rich_data())
    assert drawn is not None
    assert drawn.name == "reading"
    assert drawn.title == "Reading along the tokens"
    assert drawn.alt == (
        "Reading along the tokens. For each top unit, its strength at each token of the "
        "prompt, as a shaded cell with the value written in it."
    )
    assert drawn.static is None
    assert drawn.table == [["unit", "a", " b"], ["L1/N2+", "0.000", "2.000"]]
    viewbox, extra_css, body = _split_svg(drawn.svg)
    assert (viewbox, extra_css) == ("0 0 760 170", "")
    assert body == (
        '<rect class="bg" width="760" height="170" rx="10"/>\n'
        '<text x="20.0" y="30.0" class="title">'
        "Where along the prompt each top unit is strong</text>\n"
        '<text x="20.0" y="50.0" class="sub">Darker is stronger, relative to the unit&#x27;s '
        "own peak; the number is the strength.</text>\n"
        f"{ef.DEFS}\n"
        '<text x="170.0" y="92.0" class="small" text-anchor="middle">a</text>\n'
        '<text x="250.0" y="92.0" class="small" text-anchor="middle"> b</text>\n'
        '<text x="122.0" y="115.0" class="small" text-anchor="end">L1/N2+</text>\n'
        '<path class="fc1 cell" fill-opacity="0.08" '
        'd="M130.0 100.0L210.0 100.0L210.0 120.0L130.0 120.0Z"/>\n'
        '<text x="170.0" y="114.0" class="small" text-anchor="middle">0.0</text>\n'
        '<path class="fc1 cell" fill-opacity="0.88" '
        'd="M210.0 100.0L290.0 100.0L290.0 120.0L210.0 120.0Z"/>\n'
        '<text x="250.0" y="114.0" class="oncell" text-anchor="middle">2.0</text>\n'
        "</svg>\n"
    )

    # Many tokens shrink cells below 80, long tokens clip at 10 chars, tiny values use 1e-9 peak.
    tokens = ["abcdefghijkl"] + [f"t{i}" for i in range(9)]
    narrow_data = _rich_data().model_copy(
        update={
            "tokens": tokens,
            "reading": {"L1/N2+": [5e-10] + [0.0] * 9, "L3/N9-": [1.0] * 10},
        }
    )
    narrow = ef.reading(narrow_data)
    assert narrow is not None
    assert _split_svg(narrow.svg)[0] == "0 0 760 192"
    assert '<text x="160.0" y="92.0" class="small" text-anchor="middle">abcdefghij</text>' in (
        narrow.svg
    )
    assert 'fill-opacity="0.48" d="M130.0 100.0L190.0 100.0L190.0 120.0L130.0 120.0Z"' in narrow.svg
    assert '<text x="122.0" y="137.0" class="small" text-anchor="end">L3/N9-</text>' in narrow.svg
    assert narrow.table[0][1] == "abcdefghijkl"


def test_ablation_exact_svg_table_and_zero_peak_fallback():
    drawn = ef.ablation(_rich_data())
    assert drawn is not None
    assert drawn.name == "ablation"
    assert drawn.title == "Ablation, before and after"
    assert drawn.alt == (
        "Ablation, before and after. The probability of each of the answer's top tokens, "
        "first as the model runs, then with the explained units set to their means."
    )
    assert drawn.static is None
    assert drawn.table == [
        ["token", "before", "after"],
        [" x", "50.00%", "10.00%"],
        [" y", "20.00%", "60.00%"],
    ]
    viewbox, extra_css, body = _split_svg(drawn.svg)
    assert (viewbox, extra_css) == ("0 0 760 192", "")
    assert body == (
        '<rect class="bg" width="760" height="192" rx="10"/>\n'
        '<text x="20.0" y="30.0" class="title">'
        "The answer&#x27;s top tokens, before and after ablation</text>\n"
        '<text x="20.0" y="50.0" class="sub">Solid: as the model runs · hatched: '
        "with the explained units mean-ablated.</text>\n"
        f"{ef.DEFS}\n"
        '<text x="122.0" y="100.0" class="small" text-anchor="end"> x</text>\n'
        '<rect class="fc1" x="130.0" y="86.0" width="466.7" height="11.0" rx="1.5"/>\n'
        '<text x="602.7" y="95.0" class="small">50.0%</text>\n'
        '<rect class="fhatch" x="130.0" y="98.0" width="93.3" height="11.0" rx="1.5"/>\n'
        '<text x="229.3" y="107.0" class="small">10.0%</text>\n'
        '<text x="122.0" y="130.0" class="small" text-anchor="end"> y</text>\n'
        '<rect class="fc1" x="130.0" y="116.0" width="186.7" height="11.0" rx="1.5"/>\n'
        '<text x="322.7" y="125.0" class="small">20.0%</text>\n'
        '<rect class="fhatch" x="130.0" y="128.0" width="560.0" height="11.0" rx="1.5"/>\n'
        '<text x="696.0" y="137.0" class="small">60.0%</text>\n'
        '<path class="grid" d="M130.0 84.0L130.0 144.0"/>\n'
        '<text x="130.0" y="159.0" class="small" text-anchor="middle">0.00</text>\n'
        '<path class="grid" d="M690.0 84.0L690.0 144.0"/>\n'
        '<text x="690.0" y="159.0" class="small" text-anchor="middle">0.60</text>\n'
        '<text x="410.0" y="175.0" class="small" text-anchor="middle">probability</text>\n'
        "</svg>\n"
    )

    zero = ef.ablation(
        _rich_data().model_copy(update={"ablation": [{"token": "z", "before": 0.0, "after": 0.0}]})
    )
    assert zero is not None
    assert '<text x="690.0" y="129.0" class="small" text-anchor="middle">1.00</text>' in zero.svg


def test_groups_exact_svg_and_table():
    drawn = ef.groups(_rich_data())
    assert drawn.name == "groups"
    assert drawn.title == "Groups"
    assert drawn.alt == (
        "Groups. Each superposition, circuit and hub that holds top units, with those "
        "units listed beside it."
    )
    assert drawn.static is None
    assert drawn.table == [
        ["group", "kind", "status", "members"],
        ["C4", "circuit", "VERIFIED", "L1/N2+, L3/N9-"],
        ["H2", "hub", "REJECTED", "L5/H1"],
    ]
    viewbox, extra_css, body = _split_svg(drawn.svg)
    assert (viewbox, extra_css) == ("0 0 760 202", "")
    assert body == (
        '<rect class="bg" width="760" height="202" rx="10"/>\n'
        '<text x="20.0" y="30.0" class="title">The groups that hold the top units</text>\n'
        '<text x="20.0" y="50.0" class="sub">'
        "A superposition, circuit or hub, and its members among the top units.</text>\n"
        f"{ef.DEFS}\n"
        '<rect class="outline" x="20" y="80.0" width="720" height="22" rx="6"/>\n'
        '<text x="30.0" y="95.0" class="head">circuit C4 · VERIFIED</text>\n'
        '<text x="330.0" y="95.0" class="small">L1/N2+, L3/N9-</text>\n'
        '<rect class="outline" x="20" y="110.0" width="720" height="22" rx="6"/>\n'
        '<text x="30.0" y="125.0" class="head">hub H2 · REJECTED</text>\n'
        '<text x="330.0" y="125.0" class="small">L5/H1</text>\n'
        "</svg>\n"
    )


def test_figures_and_with_run_defaults_and_empty_shares():
    data = _rich_data()
    default_figs = ef.figures(data)
    assert [d.name for d in default_figs] == [
        "graph",
        "waterfall",
        "coverage",
        "reading",
        "ablation",
        "groups",
    ]
    assert ">answer</text>" in default_figs[0].svg
    assert "The explained share before each draw" not in default_figs[2].svg

    no_run = ef.with_run(data, None)
    assert ">answer</text>" in no_run[0].svg
    assert "The explained share before each draw" not in no_run[2].svg

    empty_shares = ef.with_run(
        data, ExplainRun(share_before=0.1, share_after=0.2, stopped="done", shares=[]), "tok"
    )
    assert ">tok</text>" in empty_shares[0].svg
    assert "The explained share before each draw" not in empty_shares[2].svg
