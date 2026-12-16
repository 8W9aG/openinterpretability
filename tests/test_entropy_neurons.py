"""The helpers behind docs/analyses/darkness-visible-entropy.md (#13728)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from entropy_neurons import (  # noqa: E402
    NULL_SPACE,
    SCREEN_CONTROL,
    TIERS,
    Totals,
    chosen_neurons,
    divisor,
    entropy_and_loss,
    folded_null_share,
    layer_norm,
    ln_share,
    measure,
    null_share,
)


def test_layer_norm_matches_torch():
    torch.manual_seed(0)
    x = torch.randn(5, 8)
    weight, bias = torch.randn(8), torch.randn(8)
    expected = torch.nn.functional.layer_norm(x, (8,), weight, bias, 1e-5)
    assert torch.allclose(layer_norm(x, weight, bias, 1e-5), expected, atol=1e-5)


def test_frozen_divisor_keeps_the_scale():
    torch.manual_seed(1)
    x = torch.randn(3, 8)
    one, zero = torch.ones(8), torch.zeros(8)
    sigma = divisor(x, 1e-5)
    # Doubling x doubles the output only when the divisor stays fixed.
    assert torch.allclose(
        layer_norm(2 * x, one, zero, 1e-5, sigma), 2 * layer_norm(x, one, zero, 1e-5), atol=1e-5
    )
    assert torch.allclose(
        layer_norm(2 * x, one, zero, 1e-5), layer_norm(x, one, zero, 1e-5), atol=1e-4
    )


def test_entropy_and_loss():
    logits = torch.tensor([[0.0, 0.0], [10.0, -10.0]])
    entropy, loss = entropy_and_loss(logits, torch.tensor([0, 1]))
    assert entropy[0].item() == pytest.approx(torch.log(torch.tensor(2.0)).item())
    assert entropy[1].item() == pytest.approx(0.0, abs=1e-6)
    assert loss[0].item() == pytest.approx(torch.log(torch.tensor(2.0)).item())
    assert loss[1].item() == pytest.approx(20.0, abs=1e-4)


def test_null_share_finds_the_bottom_direction():
    w_u = torch.diag(torch.tensor([3.0, 2.0, 0.1]))
    w_out = torch.tensor([[0.0, 0.0, 2.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    shares = null_share(w_out, w_u, 1)
    assert shares.tolist() == pytest.approx([1.0, 0.0, 2**-0.5])


def test_folded_null_share_reads_through_the_gain():
    # Raw, direction 2 is the weak one. A gain of 100 on it and 0.01 on direction 0
    # makes direction 0 the weak one of the unembedding that the model applies.
    w_u = torch.tensor([[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, 0.0]])
    w_out = torch.tensor([[1.0, -1.0, 0.0]])
    gain = torch.tensor([0.01, 1.0, 100.0])
    raw = null_share(w_out, w_u, 1).item()
    folded = folded_null_share(w_out, w_u, gain, 1).item()
    assert folded > 0.5 > raw


def test_ln_share():
    assert ln_share(0.2, 1.0) == pytest.approx(0.8)
    assert ln_share(0.0, 0.0) is None


def test_chosen_neurons_groups():
    groups = chosen_neurons(3072, 0, 30)
    named = {n for neurons in TIERS.values() for n in neurons}
    assert len(named) == 27
    assert all(groups[n] == "null_space" for n in NULL_SPACE)
    assert all(groups[n] == "screen_control" for n in SCREEN_CONTROL)
    assert groups[2123] == "core"
    randoms = [n for n, g in groups.items() if g == "random"]
    assert len(randoms) == 30 and not set(randoms) & named
    assert chosen_neurons(3072, 0, 30) == groups
    assert len(groups) == 27 + len(SCREEN_CONTROL) + 30


def test_totals_means():
    totals = Totals()
    totals.add("total", torch.tensor([1.0, -1.0]), torch.tensor([2.0, 0.0]))
    totals.add("direct", torch.tensor([0.5, 0.0]), torch.tensor([0.0, 1.0]))
    row = totals.means(2)
    assert row["d_entropy_total"] == 0.0
    assert row["abs_d_entropy_total"] == 1.0
    assert row["abs_d_entropy_direct"] == 0.25
    assert row["ln_share_entropy"] == pytest.approx(0.75)
    assert row["ln_share_loss"] == pytest.approx(0.5)


class _TinyGPT(torch.nn.Module):
    """A one-block model with GPT-2's module names: an MLP into the final LayerNorm."""

    def __init__(self, d_model=4, d_mlp=12, vocab=6):
        super().__init__()
        torch.manual_seed(2)
        self.embed = torch.nn.Embedding(vocab, d_model)
        mlp = torch.nn.Module()
        mlp.c_fc = torch.nn.Linear(d_model, d_mlp)
        proj = torch.nn.Linear(d_mlp, d_model, bias=False)
        mlp.c_proj = _Conv1D(proj.weight.T.contiguous())
        blocks = [torch.nn.Module() for _ in range(12)]
        blocks[11].mlp = mlp
        self.transformer = torch.nn.Module()
        self.transformer.h = torch.nn.ModuleList(blocks)
        self.transformer.ln_f = torch.nn.LayerNorm(d_model)
        self.lm_head = torch.nn.Linear(d_model, vocab, bias=False)

    def forward(self, ids):
        x = self.embed(ids)
        mlp = self.transformer.h[11].mlp
        x = x + mlp.c_proj(torch.nn.functional.gelu(mlp.c_fc(x)))
        return SimpleNamespace(logits=self.lm_head(self.transformer.ln_f(x)))


class _Conv1D(torch.nn.Module):
    """GPT-2's ``Conv1D``: ``x @ weight`` with weight ``[in, out]``."""

    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight)

    def forward(self, x):
        return x @ self.weight


def test_measure_matches_a_rerun_with_the_neuron_ablated():
    model = _TinyGPT().eval()
    ids = torch.randint(0, 6, (3, 5), generator=torch.Generator().manual_seed(3))
    rows, check = measure(model, ids, {0: "random", 7: "random"})
    assert check["tokens"] == 3 * 4
    assert check["max_logit_error"] < 1e-5
    # Zero ablation, total route: rerun the model with neuron 7 cut out of c_proj.
    labels = ids[:, 1:].reshape(-1)
    clean_e, clean_l = entropy_and_loss(model(ids).logits[:, :-1].reshape(-1, 6), labels)
    with torch.no_grad():
        model.transformer.h[11].mlp.c_proj.weight[7] = 0
    e, lo = entropy_and_loss(model(ids).logits[:, :-1].reshape(-1, 6), labels)
    assert rows[7]["d_entropy_zero_total"] == pytest.approx((e - clean_e).mean().item(), abs=1e-5)
    assert rows[7]["d_loss_zero_total"] == pytest.approx((lo - clean_l).mean().item(), abs=1e-5)
    assert rows[7]["ln_share_entropy"] is not None
