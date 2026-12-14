"""Tests of arm J, the implanted circuit (#13278)."""

from __future__ import annotations

import json

import torch

from openinterpretability.fix import circuit as fc
from openinterpretability.fix import family as ff
from openinterpretability.patches.apply import applied
from openinterpretability.patches.graph import Graph
from tests.conftest import VOCAB
from tests.test_fix_plan import runner  # noqa: F401  (the fixture, used by name)


def test_the_circuit_starts_at_zero_and_matches_its_two_ops(runner, tmp_path):  # noqa: F811
    model = runner.model
    x = torch.randint(1, VOCAB, (2, 8))
    base = model(x).logits
    new = fc.ImplantedCircuit(Graph(model), 1, 12, 32, 8, seed=3)
    with new:
        assert torch.equal(model(x).logits, base)
    with torch.no_grad():
        for t in (new.head["W_O"], new.w2, new.b2):
            t.normal_()
    with new, torch.no_grad():
        trained = model(x).logits
    assert not torch.allclose(trained, base)
    tensors = [t.detach() for t in new.parameters()]
    head = dict(zip(fc.HEAD_KEYS, tensors[:4], strict=True))
    mlp = dict(zip(fc.MLP_KEYS, tensors[4:], strict=True))
    fit = ff.Fit("J", {"layer": 1}, [(new.target, head, mlp)], kind="circuit")
    path = tmp_path / "j.json"
    path.write_text(json.dumps(ff.draft(fit, "m@abc", ff.Family([], [], []))))
    patch, ops = ff.checked(path, model)
    assert [op.type for op in patch.ops] == ["add_head", "add_layer"]
    assert [op.op_id for op in patch.ops] == ["j0_head", "j0"]
    with applied(model, ops), torch.no_grad():
        assert torch.allclose(model(x).logits, trained, atol=1e-5)


def test_fit_circuit_trains_a_head_and_an_mlp_after_the_last_block(runner, monkeypatch):  # noqa: F811
    family = ff.Family([ff.Item(f"a{c} has", "y", "x") for c in "bcd"], [], [])
    monkeypatch.setattr(fc, "STOP_SHARE", 1.1)
    fit = fc.fit_circuit(runner, family, 0.0, steps=3)
    ((target, head, mlp),) = fit.ops
    assert fit.arm == "J" and fit.kind == "circuit" and len(fit.losses) == 3
    assert target == "blocks.1.hook_resid_post" and set(head) == set(fc.HEAD_KEYS)
    assert head["W_Q"].shape == (16, 32) and head["W_O"].shape == (32, 16)
    assert head["W_O"].abs().sum() > 0  # the head trained away from its zero start
    assert set(mlp) == set(fc.MLP_KEYS) and fit.settings["layer"] == 1
