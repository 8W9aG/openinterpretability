"""The helpers of scripts/rome_keep.py and scripts/rome_keep_stats.py (#5167)."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import rome_keep as rk  # noqa: E402
import rome_keep_stats as stats  # noqa: E402


def _problem(seed=0, d=4, hidden=6):
    g = torch.Generator().manual_seed(seed)
    weight, bias = torch.randn(d, hidden, generator=g), torch.randn(d, generator=g)
    keys = torch.randn(20, hidden, generator=g)
    cov = keys.T @ keys / 20 + 0.1 * torch.eye(hidden)
    return weight, bias, cov, torch.randn(hidden, generator=g), torch.randn(d, generator=g)


def test_the_rank_one_update_stores_the_new_value_at_the_key():
    weight, bias, cov, key, value = _problem()
    lam, u = rk.rome_update(weight, bias, cov, key, value)
    assert torch.allclose((weight + torch.outer(lam, u)) @ key + bias, value, atol=1e-4)
    assert torch.allclose(u, torch.linalg.solve(cov, key))


def test_the_update_changes_each_column_by_u_j_times_lambda():
    weight, bias, cov, key, value = _problem(1)
    lam, u = rk.rome_update(weight, bias, cov, key, value)
    change = torch.outer(lam, u)
    for j in range(len(u)):  # neuron j's write moves along Λ, by u_j
        assert torch.allclose(change[:, j], u[j] * lam)


def test_the_random_null_has_the_same_norms_and_follows_its_seed():
    lam, u = torch.randn(4), torch.randn(6)
    a, b = rk.random_rank_one(lam, u, 3)
    assert float(a.norm()) == pytest.approx(float(lam.norm()))
    assert float(b.norm()) == pytest.approx(float(u.norm()))
    assert float(torch.outer(a, b).norm()) == pytest.approx(float(torch.outer(lam, u).norm()))
    again, other = rk.random_rank_one(lam, u, 3), rk.random_rank_one(lam, u, 4)
    assert torch.equal(a, again[0]) and not torch.equal(a, other[0])


def test_alignment_is_the_absolute_cosine_after_the_gain():
    w_in, gain = torch.tensor([1.0, 0.0]), torch.tensor([2.0, 1.0])
    assert rk.alignment(w_in, gain, torch.tensor([-1.0, 0.0])) == pytest.approx(1.0)
    assert rk.alignment(w_in, gain, torch.tensor([0.0, 3.0])) == pytest.approx(0.0)
    assert rk.alignment(w_in, gain, torch.tensor([1.0, 2.0])) == pytest.approx(2 / 8**0.5)


def test_u_loading_ranks_the_verified_neurons_among_all():
    u = torch.tensor([0.1, -5.0, 0.2, 3.0, 0.0])
    got = rk.u_loading(u, [1, 0])
    assert got["percentiles"] == [1.0, 0.25] and got["median_percentile"] == 0.625
    assert rk.u_loading(u, [])["median_percentile"] is None
    assert rk.param_name(2) == "gpt_neox.layers.2.mlp.dense_4h_to_h.weight"


def _pole(slug, kind, fact, layer, keeps, alignment=0.0, pearson=0.99, ratio=1.0):
    return {"table": "pole", "condition": kind, "fact": fact, "edit_layer": 2, "layer": layer,
            "slug": slug, "base_passes": True, "keeps": keeps, "alignment": alignment,
            "pearson": pearson, "ratio": ratio}  # fmt: skip


ROWS = [
    _pole("a", "rome", 0, 3, False, 0.9), _pole("b", "rome", 0, 3, True, 0.1),
    _pole("c", "rome", 0, 4, True, 0.2), _pole("low", "rome", 0, 1, True, pearson=1.0),
    _pole("a", "random", 0, 3, False, 0.1), _pole("b", "random", 0, 3, False, 0.5),
    _pole("c", "random", 0, 4, True, 0.3), _pole("low", "random", 0, 2, True, pearson=1.0),
    {"table": "base", "slug": "a", "readings": {"specificity": 0.8, "sensitivity": 0.9}},
    {"table": "base", "slug": "b", "readings": {"specificity": 0.9, "sensitivity": 0.9}},
    {"table": "base", "slug": "c", "readings": {"specificity": 1.0, "sensitivity": 1.0}},
    {"table": "summary", "condition": "rome", "u_loading": {"median_percentile": 0.7}},
    {"table": "summary", "condition": "random", "u_loading": {"median_percentile": 0.4}},
]  # fmt: skip


def test_the_check_counts_changed_readings_at_or_below_the_edit():
    assert stats.check(ROWS) == {"table": "check", "readings": 2, "changed": 0}
    moved = [*ROWS, _pole("x", "rome", 1, 2, True, pearson=1.0, ratio=0.9)]
    assert stats.check(moved)["changed"] == 1


def test_flips_count_by_kind_and_fact():
    got = stats.flips(ROWS)
    assert got["rome"]["total"] == 1 and got["random"]["total"] == 2
    assert got["facts_rome_fewer"] == 1 and got["random"]["distinct_poles"] == 2


def test_alignment_auroc_and_its_shuffle_null():
    assert stats.auroc([0.9], [0.1, 0.2]) == 1.0 and stats.auroc([], [0.1]) is None
    assert stats.auroc([0.5, 0.2], [0.5, 0.1]) == pytest.approx(0.625)
    got = stats.alignment_test(ROWS, "rome", shuffles=200)
    assert got["auroc"] == 1.0 and 0 < got["p"] <= 1
    no_flips = [_pole("a", "rome", 0, 3, True, 0.9), _pole("b", "rome", 0, 3, True, 0.1)]
    none_got = stats.alignment_test(no_flips, "rome", shuffles=10)
    assert none_got["auroc"] is None and none_got["p"] == pytest.approx(1 / 11, abs=1e-4)


def test_margins_and_loadings():
    got = stats.margins(ROWS)
    assert sum(got["quarter_sizes"]) == 3 and sum(got["random"]) == 2
    loads = stats.u_loadings(ROWS)
    assert loads["rome"]["above_half"] == 1 and loads["random"]["mean"] == 0.4


def test_stacked_adds_each_rank_one_edit_to_the_named_weight():
    lam, u = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 0.0, 1.0])
    one = rk.stacked({}, "w", lam, u)
    two = rk.stacked(one, "w", lam, u)
    assert torch.equal(one["w"], torch.outer(lam, u))
    assert torch.equal(two["w"], 2 * torch.outer(lam, u)) and torch.equal(one["w"], two["w"] / 2)
    assert set(rk.stacked(one, "v", lam, u)) == {"w", "v"}


def test_ranks_and_spearman():
    assert stats.ranks([3.0, 1.0, 1.0, 2.0]) == [3.0, 0.5, 0.5, 2.0]
    assert stats.spearman([1, 2, 3], [10, 20, 30]) == 1.0
    assert stats.spearman([1, 2, 3], [3, 2, 1]) == -1.0
    assert stats.spearman([1, 1, 1], [1, 2, 3]) is None and stats.spearman([1], [2]) is None


def _write(slug, kind, fact, u_abs, flipped, kl_ratio, overlap):
    return {"table": "pole", "condition": kind, "fact": fact, "slug": slug, "u_abs": u_abs,
            "u_percentile": u_abs / 10, "lookahead_flipped": flipped, "kl_ratio": kl_ratio,
            "write_overlap": overlap}  # fmt: skip


WRITES = [
    {"table": "base", "slug": "a", "lookahead_consistent": True, "output_effect": "x"},
    {"table": "base", "slug": "b", "lookahead_consistent": False, "output_effect": None},
    _write("a", "rome", 0, 9.0, True, 4.0, 0.5), _write("b", "rome", 0, 1.0, False, 1.0, 1.0),
    _write("a", "rome", 1, 2.0, False, None, 1.0), _write("b", "random", 0, 1.0, False, 1.0, 0.9),
    _write("a", "random", 0, 3.0, False, 1.0, 1.0),
]  # fmt: skip


def test_writes_counts_flips_and_ranks_u_against_the_changes():
    got = stats.writes(WRITES)
    assert (got["poles"], got["consistent_on_base"], got["with_output_effect"]) == (2, 1, 1)
    rome = got["rome"]
    assert rome["readings"] == 3 and rome["lookahead_flipped"] == 1 and rome["lookahead_broke"] == 1
    assert got["random"]["lookahead_broke"] == 0
    assert rome["lookahead_auroc"] == 1.0 and rome["kl_spearman"] == pytest.approx(0.866, abs=1e-3)
    assert rome["write_overlap_spearman"] == -1.0 and rome["median_write_overlap"] == 0.75
    assert rome["write_unchanged"] == 1 and got["random"]["lookahead_auroc"] is None
    assert stats.kl_change({"kl_ratio": None}) == 0.0


def test_steps_and_main_read_each_kind_of_file(tmp_path):
    from click.testing import CliRunner

    seq = [
        {"table": "step", "edits": 1, "object_probs": [0.9]},
        {"table": "step", "edits": 2, "object_probs": [0.2, 0.8]},
        *[r | {"fact": "sequential"} for r in ROWS if r["table"] in ("pole", "base")],
    ]
    assert stats.steps(seq) == {"table": "steps", "edits": 2, "object_probs": [0.2, 0.8],
                                "above_half": 1}  # fmt: skip
    for i, (rows, last) in enumerate(((seq, "steps"), (WRITES, "writes"), (ROWS, "u_loading"))):
        path = tmp_path / f"{i}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        out = CliRunner().invoke(stats.main, [str(path)]).output.splitlines()
        assert json.loads(out[-1])["table"] == last


def test_the_layer_and_write_figures_draw_each_run_and_reading():
    import figures_rome_keep as fig

    assert fig.keep_above(ROWS, "rome") == pytest.approx(2 / 3)
    assert fig.keep_above(ROWS, "random") == pytest.approx(1 / 3)
    layers = fig.layers([("L2", ROWS), ("L2, stacked", ROWS)])
    svg = layers.render()
    assert "L2, stacked" in svg and "ROME 66.7% and random 33.3%" in svg
    writes = fig.writes(WRITES)
    assert "A scatter of 5 readings" in writes.render()
    assert set(fig.build.__code__.co_varnames) >= {"runs", "write_rows"}


def test_second_moment_is_the_mean_outer_product_plus_the_ridge():
    from torch import nn

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            mlp = nn.Module()
            mlp.dense_4h_to_h = nn.Linear(3, 2)
            layer = nn.Module()
            layer.mlp = mlp
            self.gpt_neox = nn.Module()
            self.gpt_neox.layers = nn.ModuleList([layer])

        def forward(self, ids):
            return self.gpt_neox.layers[0].mlp.dense_4h_to_h(ids.float())

    batch = torch.tensor([[[1, 0, 2], [0, 1, 0]]])
    cov = rk.second_moment(Toy(), [batch], 0)
    h = batch.reshape(-1, 3).double()
    raw = h.T @ h / 2
    want = raw + rk.RIDGE * raw.diagonal().mean() * torch.eye(3, dtype=torch.float64)
    assert cov.dtype == torch.float32 and torch.allclose(cov.double(), want)


def test_a_run_resumes_from_its_file_and_skips_what_it_finished(tmp_path):
    out = tmp_path / "run.jsonl"
    assert rk.resumed([{"table": "base"}], out) == [{"table": "base"}]
    rows = [{"table": "base"}, {"table": "summary", "condition": "rome", "fact": 0},
            {"table": "pole", "condition": "rome", "fact": 0}]  # fmt: skip
    out.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
    got = rk.resumed([], out)
    assert got == rows and rk.finished(got) == {("rome", 0)}
