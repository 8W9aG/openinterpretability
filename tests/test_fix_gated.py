"""Tests of arm I, the mechanism-gated corrector (#13278)."""

from __future__ import annotations

import json

import pytest
import torch

from openinterpretability.fix import family as ff
from openinterpretability.fix import gated as fg
from openinterpretability.patches.apply import applied
from openinterpretability.patches.graph import Graph
from tests.conftest import VOCAB
from tests.test_fix_plan import runner  # noqa: F401  (the fixture, used by name)


def _states(n: int, shift: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 6, generator=g)
    x[:, 0] += shift
    return x * 3 + 10  # far from standardised, so the folding into w and b is tested


def test_the_gate_opens_on_wrong_copies_and_rarely_on_negatives():
    pos, right, corpus = _states(60, 4.0, 1), _states(60, -4.0, 2), _states(200, -4.0, 3)
    gate = fg.fit_gate(pos, right, corpus, "h")
    assert gate.hook == "h"
    assert gate.opens(pos).mean() > 0.9
    assert gate.opens(right).mean() <= 0.1 and gate.opens(corpus).mean() <= 0.1


def test_the_threshold_keeps_the_false_opens_of_both_negative_groups_low():
    """Overlapping groups: the cut is set for whichever negative group needs the higher one."""
    pos, right, corpus = _states(80, 1.0, 4), _states(80, -1.0, 5), _states(80, 0.0, 6)
    gate = fg.fit_gate(pos, right, corpus, "h")
    assert gate.opens(right).mean() <= 0.2 and gate.opens(corpus).mean() <= 0.2
    assert 0.0 < gate.opens(pos).mean() < 1.0


def test_the_gated_layer_matches_its_gate_and_add_layer_ops(runner, tmp_path):  # noqa: F811
    model = runner.model
    graph = Graph(model)
    x = torch.randint(1, VOCAB, (2, 8))
    base = model(x).logits
    hook = "blocks.1.hook_resid_post"
    torch.manual_seed(0)
    gate = fg.Gate(hook, torch.randn(32), 0.0, 0.0)
    new = fg.GatedLayer(graph, 1, 12, 32, gate, seed=3)
    with torch.no_grad():
        new.w2.normal_()
        new.b2.normal_()
    with new, torch.no_grad():
        trained = model(x).logits
    assert not torch.allclose(trained, base)
    params = {k: t.detach() for k, t in zip(("W1", "b1", "W2", "b2"), new.parameters(),
                                            strict=True)}  # fmt: skip
    fit = ff.Fit("I", {"layer": 1}, [(new.target, params, gate)], kind="corrector")
    path = tmp_path / "i.json"
    path.write_text(json.dumps(ff.draft(fit, "m@abc", ff.Family([], [], []))))
    patch, ops = ff.checked(path, model)
    assert [op.type for op in patch.ops] == ["gate", "add_layer"]
    assert patch.ops[1].gate == "i0_gate" and patch.ops[1].targets == [hook]
    assert patch.ops[0].params["function"]["input"] == hook
    with applied(model, ops), torch.no_grad():
        assert torch.allclose(model(x).logits, trained, atol=1e-5)
    shut = fg.GatedLayer(graph, 1, 12, 32, fg.Gate(hook, gate.w, 0.0, 1e9), seed=3)
    with torch.no_grad():
        shut.w2.copy_(new.w2)
        shut.b2.copy_(new.b2)
    with shut, torch.no_grad():
        assert torch.equal(model(x).logits, base)  # a shut gate leaves the model as it was


def test_fit_gated_puts_a_gated_corrector_after_the_last_block(runner, monkeypatch):  # noqa: F811
    family = ff.Family([ff.Item(f"a{c} has", "y", "x") for c in "bcdefgh"], [],
                       [ff.Item(f"q{c} has", "q", "q") for c in "bcdef"])  # fmt: skip
    monkeypatch.setattr(fg, "STOP_SHARE", 1.1)
    fit = fg.fit_gated(runner, family, torch.randint(1, VOCAB, (10, 8)), 0.0, steps=3)
    ((target, params, gate),) = fit.ops
    assert fit.arm == "I" and fit.kind == "corrector" and len(fit.losses) == 3
    assert target == gate.hook == "blocks.1.hook_resid_post"
    assert fit.settings == {"lambda": 0.0, "layer": 1, "steps": 3}
    assert set(params) == {"W1", "b1", "W2", "b2"}


def test_window_states_stop_at_the_token_budget(runner):  # noqa: F811
    windows = torch.randint(1, VOCAB, (5, 8))
    got = fg.window_states(runner.model, windows, "blocks.0.hook_resid_post", 12)
    assert got.shape == (12, 32)
    assert fg.window_states(runner.model, windows, "blocks.0.hook_resid_post", 100).shape[0] == 40


@pytest.mark.parametrize("share, want", [(0.0, 9.0), (0.05, 9.0), (0.5, 4.0)])
def test_cut_reads_the_ranked_negatives(share, want):
    assert fg.cut(torch.arange(10.0), share) == want
