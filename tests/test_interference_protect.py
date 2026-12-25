"""Tests for the protection of a pole's input rows during a fine-tune (#6891)."""

import torch
from torch import nn

from openinterpretability.interference.protect import (
    Protection,
    activation_protection,
    mlp_input,
    orthonormal_basis,
    output_protection,
    pole_sign,
    row_gradients,
)

H, M = 4, 3


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(H, M, bias=False)
        self.up_proj = nn.Linear(H, M, bias=False)
        self.down_proj = nn.Linear(M, H, bias=False)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed = nn.Embedding(10, H)
        self.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer in self.model.layers:
            layer.mlp = Mlp()
        self.head = nn.Linear(H, 10, bias=False)

    def forward(self, input_ids):
        x = self.model.embed(input_ids)
        for layer in self.model.layers:
            x = x + layer.mlp(x)
        return type("Out", (), {"logits": self.head(x)})()


class Tok:
    def __call__(self, text, return_tensors, truncation, max_length):
        assert (return_tensors, truncation, max_length) == ("pt", True, 256)
        return {"input_ids": torch.tensor([[ord(c) % 10 for c in text]])}


def model():
    torch.manual_seed(0)
    return Tiny()


def test_pole_sign():
    assert (pole_sign("positive"), pole_sign("negative")) == (1.0, -1.0)


def test_row_gradients_match_autograd():
    torch.manual_seed(1)
    x = torch.randn(5, H)
    gate = torch.randn(H, requires_grad=True)
    up = torch.randn(H, requires_grad=True)
    for pole in ("positive", "negative"):
        s, dg, du = row_gradients(x, gate.detach(), up.detach(), pole)
        act = pole_sign(pole) * nn.functional.silu(x @ gate) * (x @ up)
        assert torch.allclose(s, act.detach(), atol=1e-5)
        for t in range(5):
            g1, g2 = torch.autograd.grad(act[t], [gate, up], retain_graph=True)
            assert torch.allclose(dg[t], g1, atol=1e-5)
            assert torch.allclose(du[t], g2, atol=1e-5)


def test_orthonormal_basis_spans_and_pads():
    v = torch.tensor([[1.0, 0, 0, 0], [2.0, 0, 0, 0], [0, 3.0, 0, 0]])
    b = orthonormal_basis(v, 3)
    assert torch.allclose(b @ b.T, torch.diag(torch.tensor([1.0, 1.0, 0.0])), atol=1e-5)
    assert float(b[2].abs().sum()) == 0.0
    assert orthonormal_basis(torch.zeros(2, 4), 2).abs().sum() == 0
    assert orthonormal_basis(torch.zeros(0, 4), 2).shape == (2, 4)
    assert orthonormal_basis(v, 1).shape == (1, 4)


def test_project_removes_the_basis_and_keeps_the_rest():
    m = model()
    p = Protection()
    p.add(0, "gate_proj", [1], [torch.eye(H)[:2]])
    assert p.count == 1
    w = m.model.layers[0].mlp.gate_proj.weight
    w.grad = torch.ones_like(w)
    p.project(m.model.layers)
    assert w.grad[1].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert w.grad[0].tolist() == [1.0] * 4
    # a matrix with no gradient is skipped
    m.model.layers[0].mlp.up_proj.weight.grad = None
    p.add(0, "up_proj", [0], [torch.eye(H)[:1]])
    p.project(m.model.layers)


def test_mlp_input_matches_a_full_pass():
    m, tok = model(), Tok()
    seen = []
    h = m.model.layers[1].mlp.register_forward_pre_hook(lambda _m, a: seen.append(a[0][0]))
    ids = tok("abcd", "pt", True, 256)["input_ids"]
    m(ids)
    h.remove()
    got = mlp_input(m, tok, "abcd", 1, "cpu")
    assert torch.allclose(got, seen[0].detach(), atol=1e-6)


def test_activation_protection_blocks_the_poles_gradient():
    m, tok = model(), Tok()
    poles = [(0, 2, "positive", ["abcd", "efgh"]), (1, 0, "negative", ["abcd"]),
             (1, 1, "positive", [])]  # fmt: skip
    p = activation_protection(m, tok, poles, 3, "cpu", 8)
    assert p.count == 6
    # the activation's own gradient on the context has no component left after projection
    x = mlp_input(m, tok, "abcd", 0, "cpu")
    w = m.model.layers[0].mlp
    s, dg, _ = row_gradients(x, w.gate_proj.weight[2].detach(), w.up_proj.weight[2].detach(),
                             "positive")  # fmt: skip
    w.gate_proj.weight.grad = torch.zeros_like(w.gate_proj.weight)
    w.gate_proj.weight.grad[2] = dg[int(s.argmax())]
    p.project(m.model.layers)
    assert float(w.gate_proj.weight.grad[2].abs().max()) < 1e-4
    # an empty pole has an all-zero basis, so it protects nothing
    assert float(p.rows[(1, "gate_proj")][1][1].abs().sum()) == 0.0


def test_activation_protection_skips_contexts_where_the_pole_is_silent():
    m, tok = model(), Tok()
    with torch.no_grad():
        m.model.layers[0].mlp.up_proj.weight[0].zero_()
    p = activation_protection(m, tok, [(0, 0, "positive", ["abcd"])], 2, "cpu", 8)
    assert float(p.rows[(0, "up_proj")][1].abs().sum()) == 0.0


def test_output_protection_keeps_each_row_and_restores_flags():
    m, tok = model(), Tok()
    rows = {(0, "gate_proj"): [0, 2], (1, "up_proj"): [1]}
    p = output_protection(m, tok, ["abc", "defg", "hij"], rows, 2, "cpu")
    assert p.count == 3
    assert p.rows[(0, "gate_proj")][1].shape == (2, 2, H)
    assert not any(w.requires_grad for w in m.parameters())


def test_contexts_take_top_examples_then_positive_prompts_up_to_the_limit():
    from types import SimpleNamespace as N

    from openinterpretability.interference.protect import contexts

    tests = [N(kind="hard_negative", prompt="n"), N(kind="positive_holdout", prompt="p")]
    record = N(
        submission=N(top_examples=[N(text="t1"), N(text="t2")]),
        verdict=N(adversarial_test_results=tests),
    )
    assert contexts(record) == ["t1", "t2", "p"]
    assert contexts(record, 2) == ["t1", "t2"]


def test_in_half_is_stable_and_splits_the_names():
    from openinterpretability.interference.protect import in_half

    flags = [in_half(f"L1-N{i}-positive") for i in range(200)]
    assert flags == [in_half(f"L1-N{i}-positive") for i in range(200)]
    assert 60 < sum(flags) < 140


def test_matched_random_keeps_layer_pole_and_contexts_and_avoids_the_poles():
    from openinterpretability.interference.protect import matched_random

    poles = [(0, n, "positive", [f"c{n}"]) for n in range(4)] + [(1, 0, "negative", ["x"])]
    out = matched_random(poles, 12, 3)
    assert [(a, c, d) for a, _, c, d in out] == [(a, c, d) for a, _, c, d in poles]
    assert {n for layer, n, _, _ in out if layer == 0}.isdisjoint({0, 1, 2, 3})
    assert len({(layer, n) for layer, n, _, _ in out}) == 5
    assert matched_random(poles, 12, 3) == out


def test_steps_to_target_and_trailing_mean():
    from openinterpretability.interference.protect import steps_to_target, trailing_mean

    assert steps_to_target([4.0, 3.0, 2.0, 1.0], 2.5, 2) == 3
    assert steps_to_target([1.0], 2.0, 2) is None
    assert steps_to_target([4.0, 3.0, 2.0, 1.0], 2.5, 1) == 3
    assert trailing_mean([9.0, 1.0, 3.0], 2) == 2.0
    assert trailing_mean([2.0], 50) == 2.0


def test_orthonormal_basis_drops_a_direction_at_the_tolerance():
    vectors = torch.diag(torch.tensor([1.0, 0.5]))
    assert int((orthonormal_basis(vectors, 2, tol=0.5).abs().sum(1) > 0).sum()) == 1
    assert int((orthonormal_basis(vectors, 2, tol=0.4).abs().sum(1) > 0).sum()) == 2


def test_activation_protection_reads_the_strongest_tokens_first():
    m, tok = model(), Tok()
    x = mlp_input(m, tok, "abcdefgh", 0, "cpu")
    w = m.model.layers[0].mlp
    s, dg, _ = row_gradients(x, w.gate_proj.weight[1].detach(), w.up_proj.weight[1].detach(),
                             "positive")  # fmt: skip
    assert int((s > 0).sum()) >= 2
    p = activation_protection(m, tok, [(0, 1, "positive", ["abcdefgh"])], 1, "cpu", 1)
    basis = p.rows[(0, "gate_proj")][1][0, 0]
    top = dg[int(s.argmax())]
    assert abs(float(basis @ top)) > 0.999 * float(top.norm())


def test_output_protection_reads_the_last_position():
    m, tok = model(), Tok()
    rows = {(1, "up_proj"): [1]}
    p = output_protection(m, tok, ["abcd"], rows, 1, "cpu")
    w = m.model.layers[1].mlp.up_proj.weight
    for q in m.parameters():
        q.requires_grad_(False)
    w.requires_grad_(True)
    logits = m(input_ids=tok("abcd", "pt", True, 256)["input_ids"]).logits[0, -1]
    torch.log_softmax(logits, -1).max().backward()
    want = w.grad[1] / w.grad[1].norm()
    assert abs(float(p.rows[(1, "up_proj")][1][0, 0] @ want)) > 0.999


def test_trailing_mean_takes_the_last_window():
    from openinterpretability.interference.protect import trailing_mean

    assert trailing_mean([100.0, 1.0, 3.0], 2) == 2.0


def test_matched_random_draws_neurons_in_range():
    from openinterpretability.interference.protect import matched_random

    out = matched_random([(0, 1, "positive", ["a"])], 12, 0)
    assert all(isinstance(n, int) and 0 <= n < 12 and n != 1 for _, n, _, _ in out)
