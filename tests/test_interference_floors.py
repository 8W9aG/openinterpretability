"""The sides of an interference comparison: forced-open patches and reused noise."""

from __future__ import annotations

import pytest
import torch

from openinterpretability.interference.floors import Patched, Perturbed
from openinterpretability.patches.history import replay
from openinterpretability.patches.schema import Op, Patch
from openinterpretability.patches.tensors import put_tensor
from tests.test_interference import BASE, _runner


@pytest.fixture(autouse=True)
def tensor_store(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_EVIDENCE_DIR", str(tmp_path / "evidence"))


def test_forced_open_sets_force_on_gates_and_leaves_other_ops(tmp_path):
    gate = Op(op_id="g", type="gate", params={"function": {"kind": "token_match", "tokens": [5]}})
    steer = Op(
        op_id="s",
        type="steer",
        targets=["blocks.0.hook_resid_post"],
        gate="g",
        params={"vector": put_tensor(torch.randn(32))},
    )
    patch = Patch(base=BASE, ops=[gate, steer]).sealed()
    ops = replay(patch.id, {patch.id: patch}.__getitem__)
    side = Patched(_runner(), ops, "patch", tmp_path)
    opened = side.forced_open()
    (g_ref, g_op), (s_ref, s_op) = opened.ops
    assert g_op.params["force"] == "open" and g_op.params["function"]["tokens"] == [5]
    assert s_op == ops[1][1] and "force" not in s_op.params
    assert (opened.name, opened.root, opened.runner) == ("patch", tmp_path, side.runner)
    assert "force" not in side.ops[0][1].params  # the original is unchanged


def test_a_perturbed_side_draws_its_noise_once_and_reuses_it():
    base, other = _runner(0), _runner(1)
    side = Perturbed(base, other, "random")
    with side.entered() as runner:
        first = {k: v.clone() for k, v in runner.model.state_dict().items()}
    noise = side._noise
    with side.entered() as runner:
        second = {k: v.clone() for k, v in runner.model.state_dict().items()}
    assert side._noise is noise
    assert all(torch.equal(first[k], second[k]) for k in first)


def test_random_patch_stores_noise_of_each_tensor_norm_in_its_own_store(tmp_path):
    from openinterpretability.interference.floors import random_patch
    from openinterpretability.patches.tensors import load

    w = torch.randn(8, 3)
    op = Op(op_id="w", type="sparse_add", targets=["blocks.1.mlp.W_out"],
            params={"axis": "col", "index": [3], "values": put_tensor(w)})  # fmt: skip
    root = tmp_path / "noise"
    (out,), store = random_patch([("p:w", op)], str(root))
    assert store == root
    noise = load(out[1].params["values"], root)
    assert noise.shape == w.shape and not torch.equal(noise, w)
    assert torch.linalg.norm(noise) == pytest.approx(float(torch.linalg.norm(w)), rel=1e-5)
    (again,), _ = random_patch([("p:w", op)], tmp_path / "again")
    assert again[1].params["values"] == out[1].params["values"]  # the seeded noise


def test_random_patch_copies_each_gate_tensor_into_its_own_store(tmp_path):
    from openinterpretability.interference.floors import random_patch
    from openinterpretability.patches.tensors import load

    w, b = torch.randn(4), torch.randn(2)
    probe = {"kind": "linear_probe", "input": "x", "w": put_tensor(w)}
    nested = {"kind": "all", "functions": [{"kind": "linear_probe", "w": put_tensor(b)}]}
    gate = Op(op_id="g", type="gate", params={"function": probe, "inner": nested, "n": 3})
    root = tmp_path / "noise"
    (out,), store = random_patch([("p:g", gate)], root)
    assert out[1].params == gate.params  # a gate keeps its parameters
    assert torch.equal(load(probe["w"], store), w)  # and the noise store can read them
    assert torch.equal(load(nested["functions"][0]["w"], store), b)
