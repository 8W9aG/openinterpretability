"""Exact outputs of the chart helpers in openinterpretability/builder/figures/charts.py (#6491).

Each test asserts precise coordinates, paths and labels, so a changed number or string fails.
"""

from functools import partial
from types import SimpleNamespace as NS

from openinterpretability.builder.figures import charts
from openinterpretability.builder.figures.charts import (
    _axis_x,
    _bar_path,
    _causal_bars,
    _fraction_x,
    _pair_values,
    _probe_dots,
    _vocab_rows,
    _vocab_table,
    _zero_x,
)


def test_axis_x_maps_the_range_onto_the_pixels_and_rounds_to_two_places():
    assert _axis_x(3.0, lo=1.0, hi=5.0, left=10, right=110) == 60.0
    assert _axis_x(1.0, lo=0.0, hi=3.0, left=0, right=10) == 3.33


def test_axis_x_with_an_empty_range_puts_the_value_at_the_left_edge():
    assert _axis_x(2.0, lo=2.0, hi=2.0, left=10, right=110) == 10.0
    # The guard divides by one, so a value off the range moves one pixel span per unit.
    assert _axis_x(5.0, lo=2.0, hi=2.0, left=10, right=110) == 310.0


def test_fraction_x_and_zero_x_round_to_two_places():
    assert _fraction_x(0.25, left=100, right=300) == 150.0
    assert _fraction_x(1 / 3, left=0, right=10) == 3.33
    assert _zero_x(-1.5, zero=180, half=174, reach=3) == 93.0
    assert _zero_x(1.0, zero=0, half=10, reach=3) == 3.33


def test_bar_path_rounds_the_end_away_from_the_baseline():
    assert _bar_path(100, 160, 20, 11) == (
        "M100.00 20.00H156.00Q160.00 20.00 160.00 24.00V27.00Q160.00 31.00 156.00 31.00H100.00Z"
    )
    assert _bar_path(100, 40, 20, 11) == (
        "M100.00 20.00H44.00Q40.00 20.00 40.00 24.00V27.00Q40.00 31.00 44.00 31.00H100.00Z"
    )


def test_bar_path_clamps_the_radius_to_the_length_and_half_the_height():
    assert _bar_path(100, 102, 20, 11) == (
        "M100.00 20.00H100.00Q102.00 20.00 102.00 22.00V29.00Q102.00 31.00 100.00 31.00H100.00Z"
    )
    assert _bar_path(100, 160, 20, 4) == (
        "M100.00 20.00H158.00Q160.00 20.00 160.00 22.00V22.00Q160.00 24.00 158.00 24.00H100.00Z"
    )
    assert _bar_path(100, 160, 20, 11, r=3) == (
        "M100.00 20.00H157.00Q160.00 20.00 160.00 23.00V28.00Q160.00 31.00 157.00 31.00H100.00Z"
    )


def test_a_bar_of_no_length_points_forward():
    # At x1 == x0 the sign is +1. Only a signed zero shows that, in the printed tip.
    assert _bar_path(-0.0, -0.0, 20, 11) == (
        "M-0.00 20.00H-0.00Q-0.00 20.00 -0.00 20.00V31.00Q-0.00 31.00 -0.00 31.00H-0.00Z"
    )


def test_causal_bars_give_each_kind_its_offset_width_and_label():
    x = partial(_fraction_x, left=100, right=300)
    values = {"sufficiency": (0.75, " · a"), "necessity": (None, " · b")}
    assert _causal_bars(30.5, values, x=x, left=100, bar=9, gap=2) == [
        {
            "kind": "sufficiency",
            "y": 30.5,
            "w": 150.0,
            "value": 0.75,
            "label": "Sufficiency: 0.75 · a",
        },
        {"kind": "necessity", "y": 41.5, "w": None, "value": None, "label": "Necessity: — · b"},
    ]


def test_causal_bars_round_the_offset_and_the_width():
    x = partial(_fraction_x, left=0, right=10)
    values = {"sufficiency": (1 / 3, ""), "necessity": (0.123456, "")}
    bars = _causal_bars(1.004, values, x=x, left=1.111, bar=1.001, gap=1.003)
    assert [(b["y"], b["w"]) for b in bars] == [(1.0, 2.22), (3.01, 0.12)]


def _pair(index):
    suff = NS(percentile=0.9, effect=0.12345, null_median=0.0456, null_max=1.5)
    nec = NS(percentile=None, effect=-2.0, null_median=0.5, null_max=3.0)
    return NS(pair_index=index, sufficiency=suff, necessity=nec)


def test_pair_values_add_the_prompts_of_a_known_pair():
    cfs = [NS(base_prompt="A", counterfactual_prompt="B")]
    assert _pair_values(_pair(0), cfs) == {
        "sufficiency": (0.9, " · effect 0.123 (matched |effect| median 0.0456, max 1.5)\nA → B"),
        "necessity": (None, " · effect -2 (matched |effect| median 0.5, max 3)\nA → B"),
    }


def test_pair_values_of_an_unknown_pair_have_no_prompts():
    cfs = [NS(base_prompt="A", counterfactual_prompt="B")]
    assert _pair_values(_pair(1), cfs) == {
        "sufficiency": (0.9, " · effect 0.123 (matched |effect| median 0.0456, max 1.5)"),
        "necessity": (None, " · effect -2 (matched |effect| median 0.5, max 3)"),
    }


def _probe(activation, prompt, passed):
    return NS(activation=activation, prompt=prompt, passed=passed)


def test_probe_dots_dodge_in_order_and_keep_the_last_offset_when_full():
    group = [_probe(100, p, p != "q") for p in "pqrs"]
    dots = _probe_dots(group, float, 50.0, 5, 200.0)
    assert dots == [
        {"cx": 100.0, "cy": 50.0, "passed": True, "label": "passed · 100.000 (50% of max)\np"},
        {"cx": 100.0, "cy": 30.0, "passed": False, "label": "failed · 100.000 (50% of max)\nq"},
        {"cx": 100.0, "cy": 70.0, "passed": True, "label": "passed · 100.000 (50% of max)\nr"},
        {"cx": 100.0, "cy": 70.0, "passed": True, "label": "passed · 100.000 (50% of max)\ns"},
    ]


def test_probe_dots_at_exactly_one_diameter_plus_one_do_not_dodge():
    group = [_probe(100, "p", True), _probe(111, "t", True), _probe(121, "u", True)]
    assert [d["cy"] for d in _probe_dots(group, float, 50.0, 5, 200.0)] == [50.0, 50.0, 40.0]


def test_probe_dots_dodge_up_by_ten_when_that_clears():
    group = [_probe(50, "a", True), _probe(60, "b", False)]
    dots = _probe_dots(group, float, 50.0, 5, 200.0)
    assert [(d["cx"], d["cy"]) for d in dots] == [(50.0, 50.0), (60.0, 40.0)]
    assert dots[1]["label"] == "failed · 60.000 (30% of max)\nb"


def test_probe_dots_shorten_prompts_longer_than_160_characters():
    group = [_probe(10, "x" * 160, True), _probe(90, "y" * 161, True)]
    labels = [d["label"] for d in _probe_dots(group, float, 50.0, 5, 200.0)]
    assert labels == [
        "passed · 10.000 (5% of max)\n" + "x" * 160,
        "passed · 90.000 (45% of max)\n" + "y" * 157 + "…",
    ]


def test_vocab_rows_place_promoted_then_suppressed_tokens():
    x = partial(_zero_x, zero=180, half=174, reach=3)
    sides = (
        ("promoted", [("a b", 2.5), ("t" * 22, 0.0)]),
        ("suppressed", [("\n\tz", -1.0), ("u" * 23, -3.0)]),
    )
    assert _vocab_rows(sides, x, 180, 4, 11, 15, 10) == [
        {
            "promoted": True,
            "y": 4,
            "d": (
                "M180.00 4.00H321.00Q325.00 4.00 325.00 8.00"
                "V11.00Q325.00 15.00 321.00 15.00H180.00Z"
            ),
            "text": "a␣b",
            "text_x": 174,
            "anchor": "end",
            "label": "a␣b · z = +2.50 · #1 promoted",
        },
        {
            "promoted": True,
            "y": 19,
            "d": (
                "M180.00 19.00H180.00Q180.00 19.00 180.00 19.00"
                "V30.00Q180.00 30.00 180.00 30.00H180.00Z"
            ),
            "text": "t" * 22,
            "text_x": 174,
            "anchor": "end",
            "label": "t" * 22 + " · z = +0.00 · #2 promoted",
        },
        {
            "promoted": False,
            "y": 44,
            "d": (
                "M180.00 44.00H126.00Q122.00 44.00 122.00 48.00"
                "V51.00Q122.00 55.00 126.00 55.00H180.00Z"
            ),
            "text": "↵⇥z",
            "text_x": 186,
            "anchor": "start",
            "label": "↵⇥z · z = -1.00 · #2 suppressed",
        },
        {
            "promoted": False,
            "y": 59,
            "d": ("M180.00 59.00H10.00Q6.00 59.00 6.00 63.00V66.00Q6.00 70.00 10.00 70.00H180.00Z"),
            "text": "u" * 21 + "…",
            "text_x": 186,
            "anchor": "start",
            "label": "u" * 23 + " · z = -3.00 · #1 suppressed",
        },
    ]


def test_vocab_table_pads_short_lists_with_none():
    lists = {(key, side): [] for key, *_ in charts.LENSES for side in ("promoted", "suppressed")}
    lists["jacobian", "promoted"] = [("a", 1.0), ("b", 0.5)]
    lists["logit", "suppressed"] = [("c", -1.0)]
    assert _vocab_table(lists) == [
        {
            "rank": 1,
            "jacobian_promoted": ("a", 1.0),
            "jacobian_suppressed": None,
            "logit_promoted": None,
            "logit_suppressed": ("c", -1.0),
        },
        {
            "rank": 2,
            "jacobian_promoted": ("b", 0.5),
            "jacobian_suppressed": None,
            "logit_promoted": None,
            "logit_suppressed": None,
        },
    ]


def test_probe_chart_exact_row_spacing_and_right_margin():
    verdict = NS(
        policy=NS(activation_threshold=0.5),
        adversarial_test_results=[
            NS(kind="hard_negative", activation=0.2, prompt="neg", passed=True),
            NS(kind="positive_holdout", activation=0.8, prompt="pos", passed=True),
        ],
    )
    chart = charts.probe_chart(verdict, scale=1.0, width=640)
    assert chart is not None
    assert chart["left"] == 132
    assert chart["right"] == 628
    assert [row["y"] for row in chart["rows"]] == [58, 122]
    assert chart["axis_y"] == 162
    assert chart["height"] == 182
    assert chart["max_x"] == 628.0
