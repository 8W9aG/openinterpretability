"""The datastore and reft ops (patches/readers.py, #5298)."""

from __future__ import annotations

import pytest
import torch

from openinterpretability.patches.apply import applied, logits, zero_start_check
from openinterpretability.patches.readers import neighbour_logprobs
from openinterpretability.patches.schema import Op, PatchError
from openinterpretability.patches.tensors import put_tensor
from tests.test_patches import IDS, VOCAB, D, neox, tensor_store

__all__ = ["neox", "tensor_store"]  # the fixtures, used by name below

RESID = "blocks.1.hook_resid_post"
GATE = Op(op_id="g", type="gate", params={"function": {"kind": "token_match", "tokens": [7]}})


def _run(model, *ops):
    with applied(model, [(f"p:{op.op_id}", op) for op in ops]):
        return logits(model, IDS)


def _state(model):
    """The residual stream after the last block, before the final layer norm."""
    seen = []
    handle = model.gpt_neox.layers[1].register_forward_hook(
        lambda _m, _a, out: seen.append(out[0] if isinstance(out, tuple) else out)
    )
    logits(model, IDS)
    handle.remove()
    return seen[0]


def _store(target="hook_logits", gate=None, **params):
    torch.manual_seed(4)
    base = {"keys": put_tensor(torch.randn(9, D)), "k": 4, "temperature": 10.0, "input": RESID,
            "values": put_tensor(torch.tensor([1, 2, 3, 1, 2, 3, 4, 4, 49]))}  # fmt: skip
    return Op(op_id="d", type="datastore", targets=[target], params=base | params, gate=gate)


def _neighbours(states, op, k=4, temperature=10.0):
    """The kNN distribution, calculated one position at a time."""
    from openinterpretability.patches.tensors import load

    keys, tokens = load(op.params["keys"]), load(op.params["values"]).long()
    out = torch.zeros(1, states.shape[1], VOCAB)
    for i, h in enumerate(states[0]):
        d = ((keys - h) ** 2).sum(-1)
        near = d.argsort()[:k]
        for j, vote in zip(near, torch.softmax(-d[near] / temperature, 0), strict=True):
            out[0, i, tokens[j]] += vote
    return out


@pytest.mark.parametrize("lam", [0.25, 1.0])
def test_a_datastore_mixes_the_neighbours_into_the_next_token(neox, lam):
    op = _store(scale=lam)
    p_model = logits(neox, IDS).softmax(-1)
    expected = (1 - lam) * p_model + lam * _neighbours(_state(neox), op)
    got = _run(neox, op).softmax(-1)
    assert torch.allclose(got, expected, atol=1e-5)
    assert not torch.allclose(got, p_model, atol=1e-3)


def test_a_datastore_at_zero_strength_keeps_the_logits(neox):
    assert zero_start_check(neox, [("p:d", _store())], IDS) == 0.0


def test_a_gated_datastore_is_silent_where_its_gate_is_shut(neox):
    base, full = logits(neox, IDS), _run(neox, _store(scale=0.5))
    got = _run(neox, GATE, _store(scale=0.5, gate="g"))
    assert torch.allclose(got[:, [1, 3]], full[:, [1, 3]], atol=1e-5)
    assert torch.equal(got[:, [0, 2, 4, 5]], base[:, [0, 2, 4, 5]])


def test_a_datastore_scale_beyond_one_gives_the_neighbours_alone(neox):
    assert torch.equal(_run(neox, _store(scale=3.0)), _run(neox, _store(scale=1.0)))


def test_a_datastore_targets_the_logits_only(neox):
    with pytest.raises(PatchError, match=r"^datastore op 'd' targets hook_logits, not \['blocks"):
        _run(neox, _store(target=RESID))


def test_a_datastore_keeps_a_bfloat16_models_dtype(neox):
    neox.to(torch.bfloat16)
    with torch.no_grad(), applied(neox, [("p:d", _store(scale=0.5))]):
        assert neox(input_ids=IDS).logits.dtype == torch.bfloat16


def test_all_keys_vote_when_there_are_fewer_than_k():
    keys, tokens = torch.tensor([[0.0], [2.0]]), torch.tensor([0, 1])
    got = neighbour_logprobs(torch.zeros(1, 1, 1), keys, tokens, 5, 2.0, 2).exp()
    assert torch.allclose(got[0, 0], torch.tensor([0.0, -2.0]).softmax(0))  # 2² / 2


def _reft(gate=None, **changes):
    torch.manual_seed(6)
    r = torch.linalg.qr(torch.randn(D, 3))[0].T
    params = {"R": r, "W": torch.randn(3, D), "b": torch.randn(3)} | changes
    return Op(op_id="t", type="reft", targets=[RESID], gate=gate,
              params={k: put_tensor(v) for k, v in params.items()}), params  # fmt: skip


def test_a_reft_op_sets_the_state_inside_its_subspace_only(neox):
    op, p = _reft()
    h = _state(neox)
    with applied(neox, [("p:t", op)]):
        got = _state(neox)
    # The hook of _state runs after the op's hook, so it reads the edited state.
    assert torch.allclose(got @ p["R"].T, h @ p["W"].T + p["b"], atol=1e-4)
    outside = torch.eye(D) - p["R"].T @ p["R"]
    assert torch.allclose(got @ outside, h @ outside, atol=1e-4)


def test_a_reft_op_that_projects_as_it_reads_is_the_identity(neox):
    r = torch.linalg.qr(torch.randn(D, 3))[0].T
    op, _ = _reft(R=r, W=r, b=torch.zeros(3))
    assert zero_start_check(neox, [("p:t", op)], IDS, strength=1.0) == 0.0


def test_a_reft_op_follows_its_strength_and_its_gate(neox):
    op, _ = _reft()
    assert zero_start_check(neox, [("p:t", op)], IDS) == 0.0
    base, full = logits(neox, IDS), _run(neox, op)
    got = _run(neox, GATE, _reft(gate="g")[0])
    assert torch.allclose(got[:, [1, 3]], full[:, [1, 3]], atol=1e-5)
    assert torch.allclose(got[:, [0, 2, 4, 5]], base[:, [0, 2, 4, 5]], atol=1e-5)
    assert not torch.allclose(full, base, atol=1e-3)
