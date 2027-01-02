"""Tests for scripts/spectral_cut_narrow.py and the optimal shrinker (#16312)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import spectral_cut_narrow as scn
from spectral_cut_math import dg_hard_threshold, mp_median, optimal_shrinkage


def test_shrinkage_matches_the_square_formula():
    """For a square matrix the shrinker is sqrt(y^2 - 4) in units of the noise."""
    noise = 1.0 / math.sqrt(mp_median(1.0))  # a median singular value of 1 gives this noise
    s = torch.tensor([10.0, 5.0, 1.0, 0.5, 0.2], dtype=torch.float64)
    got = optimal_shrinkage(s, 5, 5)
    for value, shrunk in zip(s[:2].tolist(), got[:2].tolist(), strict=True):
        assert shrunk == pytest.approx(math.sqrt(value**2 - 4 * noise**2), rel=1e-9)
    assert got[2:].tolist() == [0.0, 0.0, 0.0]


def test_shrinkage_recovers_a_planted_spike_better_than_the_hard_cut():
    """On a low-rank signal in white noise, shrinkage has the lower Frobenius error."""
    generator = torch.Generator().manual_seed(0)
    m, n = 100, 400
    u = torch.linalg.qr(torch.randn(m, 3, generator=generator)).Q
    v = torch.linalg.qr(torch.randn(n, 3, generator=generator)).Q
    signal = (u * torch.tensor([3.0, 2.0, 1.5])) @ v.T
    noisy = signal + torch.randn(m, n, generator=generator) / math.sqrt(n)
    left, s, vh = torch.linalg.svd(noisy, full_matrices=False)
    hard = (left * (s * dg_hard_threshold(s, m, n)[3])) @ vh
    smooth = (left * optimal_shrinkage(s, m, n)) @ vh
    assert (smooth - signal).norm() < (hard - signal).norm() < (noisy - signal).norm()


def test_shrinkage_keeps_a_change_with_no_bulk():
    s = torch.tensor([3.0, 0.0, 0.0])
    assert optimal_shrinkage(s, 3, 3).tolist() == [3.0, 0.0, 0.0]


@pytest.fixture
def toy():
    """A base model, a planted low-rank change of its matrix, and the change's SVDs."""
    generator = torch.Generator().manual_seed(1)
    model = torch.nn.Linear(40, 32)
    base = {n: p.detach().clone() for n, p in model.named_parameters()}
    spike = 9 * torch.outer(torch.ones(32) / 32**0.5, torch.ones(40) / 40**0.5)
    delta = {"weight": spike + 0.05 * torch.randn(32, 40, generator=generator),
             "bias": torch.ones(32)}  # fmt: skip
    return model, base, delta, scn.factorise(delta)


def edited(toy, kind, value=None):
    """The change that one edit of the toy model writes."""
    _, _, delta, factors = toy
    return dict(scn.changes(scn.Edit(kind, value), delta, factors))


def test_only_matrices_are_factorised(toy):
    assert set(toy[3]) == {"weight"}


def test_the_cut_and_the_bulk_add_up_to_the_fine_tune(toy):
    hard, bulk = edited(toy, "dg_hard")["weight"], edited(toy, "bulk")["weight"]
    full = edited(toy, "fine_tune")["weight"]
    assert torch.allclose(hard + bulk, full, atol=1e-5)
    assert hard.norm() > 8.5 and bulk.norm() < 3


def test_a_spectral_edit_keeps_the_full_bias_and_wise_ft_scales_it(toy):
    assert edited(toy, "shrinkage")["bias"].tolist() == [1.0] * 32
    assert edited(toy, "wise_ft", 0.25)["bias"].tolist() == [0.25] * 32
    assert torch.allclose(edited(toy, "wise_ft", 0.25)["weight"], toy[2]["weight"] * 0.25)


def test_the_random_cut_matches_the_hard_cut_in_norm_and_repeats(toy):
    hard = edited(toy, "dg_hard")["weight"]
    first, again = (edited(toy, "random_matched", 2)["weight"] for _ in range(2))
    assert float(first.norm()) == pytest.approx(float(hard.norm()), rel=1e-4)
    assert torch.equal(first, again)
    assert not torch.allclose(first, hard)


def test_the_threshold_sweep_orders_by_multiple_and_holds_dg_hard_at_one(toy):
    norms = [float(edited(toy, "threshold", m)["weight"].norm()) for m in (0.1, 0.5, 1.0, 1000.0)]
    assert norms == sorted(norms, reverse=True)
    assert norms[2] == pytest.approx(float(edited(toy, "dg_hard")["weight"].norm()))
    assert norms[3] == 0.0


def test_an_unknown_spectral_edit_is_refused(toy):
    with pytest.raises(ValueError, match="nothing is not a spectral edit"):
        edited(toy, "nothing")


def test_apply_edit_writes_from_the_base_each_time(toy):
    model, base, delta, factors = toy
    scn.apply_edit(model, base, scn.Edit("fine_tune"), delta, factors)
    got = scn.apply_edit(model, base, scn.Edit("wise_ft", 0.5), delta, factors)
    assert torch.allclose(model.bias, base["bias"] + 0.5)
    whole = math.sqrt(sum(float((d**2).sum()) for d in delta.values()))
    assert got["change_norm"] == pytest.approx(whole / 2, rel=1e-3)


def test_apply_edit_reports_a_weight_that_did_not_take(toy):
    model, base, delta, factors = toy
    model.half()  # half precision cannot hold the float32 target
    with pytest.raises(RuntimeError, match="fine_tune: bias did not take"):
        scn.apply_edit(model, base, scn.Edit("fine_tune"), delta, factors)


def test_matrix_rows_give_both_ranks_and_norms(toy):
    (row,) = scn.matrix_rows(toy[3])
    assert (row["name"], row["shape"], row["rank"]) == ("weight", [32, 40], 32)
    assert 1 <= row["kept_hard"] <= row["kept_shrinkage"] < 32
    assert row["norm_shrinkage"] < row["norm"] and row["norm_hard"] < row["norm"]


def test_the_plan_has_one_name_for_each_edit():
    names = [edit.name for edit in scn.plan()]
    assert len(set(names)) == len(names) == 21
    assert {"wise_ft:0.5", "threshold:1.5", "random_matched:0"} <= set(names)


def test_done_edits_reads_only_the_summaries():
    lines = [{"table": "run"}, {"table": "pole", "condition": "bulk"},
             {"table": "summary", "condition": "dg_hard"}]  # fmt: skip
    assert scn.done_edits(lines) == {"dg_hard"}


def test_sst2_accuracy_reads_each_prompt_at_its_own_last_token():
    """The toy model says positive (1) after a 7, so a padded row must not read its pad."""

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask):
            logits = torch.zeros(*input_ids.shape, 10)
            logits[..., 1] = (input_ids == 7).float()
            logits[..., 0] = (input_ids != 7).float()
            return SimpleNamespace(logits=logits)

    words = {"negative": [0], "positive": [1], "a": [7], "b": [3, 7], "c": [7, 7, 3]}
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: words[text])
    pairs = [("a", "positive"), ("b", "positive"), ("c", "negative"), ("a", "negative")]
    assert scn.sst2_accuracy(Toy(), tokenizer, pairs) == {"sst2_correct": 3, "sst2_items": 4}


def test_remaining_skips_done_edits_and_keeps_only_the_named_ones():
    """A sweep runs what is left, and ``--only`` narrows it."""
    done = [{"table": "summary", "condition": "fine_tune"}]
    assert [e.name for e in scn.remaining(done)] == [e.name for e in scn.plan()[1:]]
    assert [e.name for e in scn.remaining([], ("bulk", "fine_tune"))] == ["fine_tune", "bulk"]
    assert scn.remaining(done, ("fine_tune",)) == []


def test_remaining_refuses_an_unknown_edit():
    """A misspelt edit stops the sweep, because it would otherwise run nothing."""
    with pytest.raises(ValueError, match="finetune"):
        scn.remaining([], ("finetune",))


def test_leading_takes_the_fewest_directions_that_reach_the_share():
    """The direction that crosses the share is kept, and a first one that does stands alone."""
    s = torch.tensor([3.0, 2.0, 1.0])  # energies 9, 4, 1 of 14
    assert scn.leading(s, 0.15).tolist() == [True, False, False]
    assert scn.leading(s, 9 / 14).tolist() == [True, False, False]
    assert scn.leading(s, 0.65).tolist() == [True, True, False]
    assert scn.leading(torch.zeros(2), 0.15).tolist() == [False, False]


def test_the_energy_cut_and_its_rest_add_up_to_the_change():
    """The control holds each direction that the cut drops, unscaled."""
    s = torch.tensor([3.0, 2.0, 1.0])
    generator = torch.Generator()
    cut = scn.edited_values(scn.Edit("energy", 0.65), s, 3, 3, generator)
    rest = scn.edited_values(scn.Edit("energy_rest", 0.65), s, 3, 3, generator)
    assert cut.tolist() == [3.0, 2.0, 0.0]
    assert torch.equal(cut + rest, s)
