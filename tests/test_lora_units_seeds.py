"""The cross-seed comparison of scripts/lora_units_seeds.py (#7022)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import lora_units_seeds as ls  # noqa: E402


def test_correlation_ignores_the_mean_and_the_scale():
    a = torch.tensor([1.0, 2.0, 4.0, 3.0])
    assert ls.correlation(a, 3 * a + 7) == pytest.approx(1.0)
    assert ls.correlation(a, -a) == pytest.approx(-1.0)


def test_top_overlap_takes_at_least_one_token():
    a = torch.tensor([3.0, 1.0, -2.0])
    assert ls.top_overlap(a, a) == 1.0
    assert ls.top_overlap(a, -a) == 0.0


def test_a_direction_and_its_negative_are_one_adapter():
    a = torch.randn(400, generator=torch.Generator().manual_seed(0))
    other = torch.randn(400, generator=torch.Generator().manual_seed(1))
    row = ls.pair_row(a, -a, other)
    assert (row["correlation"], row["top_overlap"]) == (-1.0, 1.0)
    assert abs(row["shuffled_correlation"]) < 0.2
    assert row["shuffled_top_overlap"] < 0.5


def test_shuffled_repeats_and_depends_on_its_seed():
    a = torch.arange(50.0)
    assert torch.equal(ls.shuffled(a), ls.shuffled(a))
    assert not torch.equal(ls.shuffled(a), a)
    assert not torch.equal(ls.shuffled(a), ls.shuffled(a, seed=1))


def test_record_projects_the_input_of_each_projection_without_the_first_token():
    class Mlp(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up_proj = torch.nn.Linear(2, 3, bias=False)
            self.down_proj = torch.nn.Linear(3, 2, bias=False)

        def forward(self, x):
            return self.down_proj(self.up_proj(x))

    mlps = [Mlp(), Mlp()]
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=m) for m in mlps]))
    directions = {"layers.1.up_proj": torch.randn(2, 4), "layers.1.down_proj": torch.randn(3, 4)}
    seen = ls.record(model, directions)
    x = torch.randn(1, 5, 2)
    for mlp in mlps:
        mlp(x)
    up, down = seen["layers.1.up_proj"], seen["layers.1.down_proj"]
    assert (len(up), len(down)) == (1, 1)
    assert torch.allclose(up[0], x[0, 1:] @ directions["layers.1.up_proj"])
    hidden = mlps[1].up_proj(x)[0, 1:]
    assert torch.allclose(down[0], hidden @ directions["layers.1.down_proj"])


def test_summary_row_takes_medians_without_signs_and_counts_the_flips():
    base = {"proj": "up_proj", "seeds": [1, 2], "top_overlap": 0.5,
            "shuffled_correlation": -0.1, "shuffled_top_overlap": 0.0}  # fmt: skip
    rows = [{**base, "cosine": c, "correlation": c / 2} for c in (-0.8, 0.6, -0.4)]
    got = ls.summary_row(rows)
    assert (got["layers"], got["flipped"]) == (3, 2)
    assert (got["median_cosine"], got["median_correlation"]) == (0.6, 0.3)
    assert got["median_shuffled_correlation"] == 0.1
