"""The figures of papers/granger-development, drawn from small made-up results (#4588)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import figures_granger as fg  # noqa: E402

A = "EleutherAI--pythia-70m/L0/N7-positive"
B = "EleutherAI--pythia-70m/L2/N9-negative"
TABLE = [[[0, 0], [10, 2], [10, 0]],
         [[10, 1], [0, 0], [10, 0]],
         [[10, 0], [10, 0], [20, 4]]]  # fmt: skip
KEPT = [[[0, 0], [10, 1], [10, 0]],
        [[10, 0], [0, 0], [10, 0]],
        [[10, 0], [10, 0], [20, 0]]]  # fmt: skip


def _rows() -> list[dict]:
    """Result rows with a structure, two nulls and two links, as ``analyse`` writes them."""
    return [
        {"table": "setup"},
        {"series": "mean", "table": "structure", "by_layer": [[[1, 1]]]},
        {"series": "top", "table": "structure", "links_from": "found", "by_layer": TABLE,
         "order_p": 0.0123},
        {"series": "top", "table": "structure", "links_from": "kept", "by_layer": KEPT,
         "order_p": 0.5},
        {"series": "top", "table": "null", "kind": "shift", "draws": 4, "observed": 7,
         "max": 3, "p_value": 0.2, "counts": [0, 1, 3, 3]},
        {"series": "top", "table": "null", "kind": "shuffle", "draws": 4, "observed": 7,
         "max": 1, "p_value": 0.2, "counts": [0, 0, 1, 0]},
        {"series": "top", "table": "link", "cause": A, "effect": B, "p": 1e-9, "lag": 2},
        {"series": "top", "table": "link", "cause": B, "effect": A, "p": 1e-3, "lag": 1},
    ]  # fmt: skip


def _series(steps: int = 10) -> list[dict]:
    """Measurement rows for poles A and B, and a third pole that no figure uses."""
    rows = [{"table": "loss", "step": 1000 * (t + 1), "loss": 4.0} for t in range(steps)]
    for slug, scale in ((A, 1.0), (B, -2.0), ("other", 5.0)):
        rows += [{"table": "pole", "slug": slug, "step": 1000 * (t + 1), "top": scale * t}
                 for t in range(steps)]  # fmt: skip
    return rows


def test_rates_give_links_over_pairs_and_none_for_an_empty_cell():
    assert fg.rates([[[0, 0], [10, 2]], [[4, 1], [8, 0]]]) == [[None, 0.2], [0.25, 0.0]]


def test_order_rate_pools_the_cells_that_it_keeps():
    assert fg._order_rate(TABLE, lambda i, j: i < j) == 2 / 30
    assert fg._order_rate(TABLE, lambda i, j: i > j) == 1 / 30
    assert fg._order_rate(TABLE, lambda i, j: i == j) == 4 / 20
    assert fg._order_rate([[[0, 0]]], lambda i, j: True) == 0.0


def test_layer_title_names_the_larger_direction():
    assert fg._layer_title(0.02, 0.0) == "Links point up the layers, and none point down"
    assert "up the layers at 2.0 times" in fg._layer_title(0.02, 0.01)
    assert "up the layers at 1.0 times" in fg._layer_title(0.01, 0.01)
    assert "down the layers at 4.0 times" in fg._layer_title(0.01, 0.04)


def test_per_gives_links_per_ten_thousand_pairs():
    assert fg._per(0.00123) == "12.3"


def test_short_names_the_layer_the_neuron_and_the_sign():
    assert fg.short(A) == "layer 0, neuron 7, positive pole"
    assert fg.short(B) == "layer 2, neuron 9, negative pole"


def test_bins_count_the_draws_by_left_edge():
    assert fg._bins([0, 1, 3, 3, 4], 2) == {0: 2, 2: 2, 4: 1}
    assert fg._bins([5, 5], 1) == {5: 2}


def test_pair_series_gives_each_step_in_order():
    rows = _series(3)
    assert fg.pair_series(rows[::-1], A, B) == [(1000, 0.0, 0.0), (2000, 1.0, -2.0),
                                                (3000, 2.0, -4.0)]  # fmt: skip


def test_span_pads_a_tenth_and_a_flat_series_by_one():
    assert fg._span([0.0, 10.0]) == (-1.0, 11.0)
    assert fg._span([2.0, 2.0]) == (1.0, 3.0)


def test_main_keeps_the_top_series_and_rows_with_no_series():
    rows = _rows()
    assert [r["by_layer"] for r in fg._main(rows, "structure")] == [TABLE, KEPT]
    assert fg._structure(rows, "kept")["by_layer"] == KEPT
    assert fg._main(rows, "setup") == [{"table": "setup"}]


def test_layers_shades_each_cell_by_its_rate():
    svg = fg.layers(_rows()).render()
    assert "Links point up the layers at 2.0 times" in svg
    assert 'fill-opacity="1.00"' in svg  # the highest rate, 4 of 20
    assert 'fill-opacity="0.54"' in svg  # 2 of 10: half the highest rate
    assert svg.count('class="fc1"') == 3 + 1  # the cells with a link, in the two tables
    assert "All links (7)" in svg and "Conditioned links (1)" in svg
    assert "p = 0.0123" in svg and "p = 0.5000" in svg


def test_nulls_draw_each_draw_and_the_observed_count():
    svg = fg.nulls(_rows()).render()
    assert "The real series give 7 links. No null draw gives more than 3" in svg
    assert "Shift null: p = 0.200" in svg and "Shuffle null: p = 0.200" in svg
    assert svg.count('class="fneutral"') == 3 + 2  # bins 0, 1, 3 and bins 0, 1
    assert svg.count("real: 7 \u2192") == 2  # far beyond the draws, so marked at the edge


def test_nulls_draw_a_line_at_a_real_count_among_the_draws():
    rows = [r | {"observed": 2} if r.get("table") == "null" else r for r in _rows()]
    svg = fg.nulls(rows).render()
    assert svg.count("real: 2<") == 2 and "\u2192" not in svg


def test_frames_take_each_early_point_then_every_fourth_and_the_last():
    assert fg.frames(list(range(30))) == [*range(20), 20, 24, 28, 29]
    assert fg.frames(list(range(25))) == [*range(20), 20, 24]  # the last is a fourth point
    assert fg.frames(list(range(5))) == [0, 1, 2, 3, 4]


def test_pair_steps_through_the_frames_and_rests_on_the_last():
    fig = fg.pair(_rows(), _series(23))
    svg = fig.render()
    assert "layer 0, neuron 7, positive pole" in svg and "2 lags of" in svg
    # Steps 1k to 20k each, then 21k, then 23k as the last.
    for step in ("1,000", "2,000", "20,000", "21,000", "23,000"):
        assert svg.count(f"step {step}<") == 1
    assert "step 22,000" not in svg
    assert fig.motion.count("@keyframes ringdot") == 2
    assert "@keyframes stepnow21" in fig.motion and "@keyframes stepnow22" not in fig.motion


def test_pair_names_one_lag_in_the_singular():
    rows = [r | {"lag": 1} if r.get("table") == "link" else r for r in _rows()]
    assert "chose 1 lag of" in fg.pair(rows, _series(5)).render()


def test_build_gives_three_figures_and_one_moves():
    figures = fg.build(_rows(), _series(6))
    assert sorted(figures) == ["layers.svg", "nulls.svg", "pair.svg"]
    assert [n for n, f in figures.items() if f.motion] == ["pair.svg"]
