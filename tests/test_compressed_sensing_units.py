"""The fits of scripts/sparse_recovery.py and the figures of #5602, on made-up data."""

import doctest
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import compressed_sensing_units  # noqa: E402
import figures_compressed_sensing as fcs  # noqa: E402
import sparse_recovery as csu  # noqa: E402
import spex_units  # noqa: E402


def test_doctests_pass():
    """Every docstring example of the three scripts runs and gives its output."""
    for module in (compressed_sensing_units, csu, fcs, spex_units):
        assert doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE).failed == 0


def _sparse(seed: int = 0, rows: int = 200, cols: int = 30):
    """Random 0/1 masks and a response that only columns 3 and 7 raise."""
    gen = torch.Generator().manual_seed(seed)
    x = (torch.rand(rows, cols, generator=gen) < 0.5).float()
    return x, 0.6 * x[:, 3] + 0.3 * x[:, 7] + 0.01 * torch.randn(rows, generator=gen)


def test_l1_fit_finds_the_sparse_columns():
    """The L1 fit ranks the two true columns first, and predicts the held-out rows."""
    x, y = _sparse()
    fit = csu.l1_fit(x, y, 160)
    assert csu.ranked(fit["weights"])[:2] == [3, 7]
    assert fit["r2"] > 0.9


def test_l1_fit_without_held_out_rows_scores_zero():
    """With no held-out row, the fit has no R² to measure, and reports 0."""
    x, y = _sparse()
    assert csu.l1_fit(x, y, len(y))["r2"] == 0.0


def test_omp_picks_the_sparse_columns():
    """Orthogonal matching pursuit picks the larger true column, then the other."""
    x, y = _sparse()
    xs, ys, *_ = csu.standardise(x, y)
    assert csu.omp(xs, ys, 2) == [3, 7]


def test_pairs_order_follows_a_pair():
    """A response that needs two units together orders them first."""
    gen = torch.Generator().manual_seed(1)
    x = (torch.rand(400, 6, generator=gen) < 0.5).float()
    y = 0.2 * x[:, 0] + x[:, 0] * x[:, 1]
    found = csu.pairs_order(x, y, list(range(6)), 320)
    assert found["order"][:2] == [0, 1]
    assert found["nonzero_pairs"] >= 1


def test_pairs_order_starts_from_a_pair():
    """When only a pair raises the response, the order starts from that pair."""
    gen = torch.Generator().manual_seed(3)
    x = (torch.rand(400, 6, generator=gen) < 0.5).float()
    y = x[:, 2] * x[:, 4] - 0.3 * x[:, 2] - 0.3 * x[:, 4]
    found = csu.pairs_order(x, y, list(range(6)), 320)
    assert sorted(found["order"][:2]) == [2, 4]
    assert found["r2"] > found["first_r2"]


def test_pairs_order_stops_when_nothing_helps():
    """With no unit and no pair that raises the response, the order is empty."""
    gen = torch.Generator().manual_seed(2)
    x = (torch.rand(400, 4, generator=gen) < 0.5).float()
    y = -0.5 * x[:, 0] - 0.5 * x[:, 1]
    assert csu.pairs_order(x, y, list(range(4)), 320)["order"] == []


def test_first_at_and_overlap():
    """The set size that first reaches the target, and the overlap of two sets."""
    assert csu.first_at([0.2, 0.8995, 0.95], 0.9) == 2  # within the tolerance
    assert csu.first_at([], 0.9) is None
    assert csu.overlap([], [1]) == {"jaccard": 0.0, "recall": 0.0}


def _rows() -> list[dict]:
    """Results for two prompts, in the form that ``run_prompt`` writes them."""
    rows = []
    for model, prompt, reach in (("EleutherAI/pythia-70m", "A week has seven", None),
                                 ("Qwen/Qwen2.5-0.5B", "The sun rises", 12)):  # fmt: skip
        head = {"model": model, "prompt": prompt}
        rows.append(head | {"table": "greedy", "size": 20, "forward": 400, "path": [0, 0.5, 0.9]})
        rows.append(head | {"table": "random", "coverage": [0.0]})
        for keep, m, best in ((0.5, 50, -0.01), (0.5, 100, 0.95), (0.2, 100, 0.7),
                              (0.8, 100, 0.3)):  # fmt: skip
            rows.append(head | {
                "table": "sensing", "keep": keep, "m": m, "l1_best": best, "l1_r2": -0.2,
                "l1_to_0.9": reach if m == 100 and keep == 0.5 else None,
                "hybrid": {"reached": m == 100, "forward": 300}})  # fmt: skip
    return rows


def test_figures_draw_from_the_rows():
    """Each figure draws, and its alt text gives the rows' values."""
    figures = fcs.build(_rows())
    assert set(figures) == {"recovery.svg", "passes.svg", "keep.svg"}
    assert "0.00 at 50" in figures["recovery.svg"].alt  # a negative best is drawn at zero
    assert "masks, then the L1 sets alone not reached" in figures["passes.svg"].alt
    assert "masks, then the L1 sets alone 112" in figures["passes.svg"].alt
    assert "p 0.2 best 0.70" in figures["keep.svg"].alt
    for figure in figures.values():
        assert "<svg" in figure.render()


def test_subset_row_finds_a_pair_that_degree_one_misses():
    """A response that is a product of two signs is explained by degree 2, not by degree 1."""
    gen = torch.Generator().manual_seed(2)
    keep = torch.rand(600, 8, generator=gen) < 0.5
    s = spex_units.signs(keep)
    y = s[:, 0] * s[:, 1]
    row = spex_units.subset_row(s, keep.float(), y, 480, list(range(8)), [0, 1])
    assert row["fourier1_r2"] < 0.2
    assert row["fourier2_r2"] > 0.9
    assert row["fourier2_pair_share_top20"] > 0
    assert row["greedy_in_subset"] == 1.0
    assert row["zero_one_pairs_r2"] > 0.9


def test_subset_row_on_a_first_order_response_adds_no_pair():
    """A response that adds single units gives degree 1 the whole fit, and pairs add little."""
    gen = torch.Generator().manual_seed(3)
    keep = torch.rand(600, 8, generator=gen) < 0.5
    s = spex_units.signs(keep)
    y = 0.5 * s[:, 2] + 0.2 * s[:, 5]
    row = spex_units.subset_row(s, keep.float(), y, 480, list(range(8)), [2, 5])
    assert row["fourier1_r2"] > 0.9
    assert row["fourier2_r2"] - row["fourier1_r2"] < 0.05
