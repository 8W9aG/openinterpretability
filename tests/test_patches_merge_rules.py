"""The weighted and ties merge rules, and the gate conflict check (#5298)."""

from __future__ import annotations

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.patches import history
from openinterpretability.patches.apply import applied, logits
from openinterpretability.patches.gate_overlap import gate_overlaps, gate_pairs
from openinterpretability.patches.mean import parent_weights, rescaled
from openinterpretability.patches.schema import Op, PatchError, ref
from openinterpretability.patches.store import PatchStore
from openinterpretability.patches.tensors import load, put_tensor
from openinterpretability.patches.ties import disjoint_mean, ties_ops, trimmed
from tests.test_patches import BASE, IDS, MLP, D, lookup_of, neox, patch, tensor_store

__all__ = ["neox", "tensor_store"]  # the fixtures, used by name below

W_OUT = "blocks.1.mlp.W_out"
RESID = "blocks.1.hook_resid_post"


def dense(op_id, value=None, target=W_OUT, gate=None, **params):
    delta = {"delta": put_tensor(torch.randn(D, MLP) if value is None else value)}
    return Op(op_id=op_id, type="dense_add", targets=[target], params=delta | params, gate=gate)


def branches(*groups):
    """A root, and one branch on it for each group of ops."""
    root = patch([])
    return root, [patch(list(ops), parents=[root.id]) for ops in groups]


def scales(tip, *patches):
    return {r.split(":")[1]: o.params.get("scale", 1.0)
            for r, o in history.replay(tip.id, lookup_of(*patches, tip))}  # fmt: skip


def weighted(parents, weights, *patches):
    return history.merge([p.id for p in parents], [],
                         {"resolution": "weighted", "weights": weights},
                         lookup_of(*patches))  # fmt: skip


# --- weighted ---------------------------------------------------------------------------------


def test_a_weighted_merge_gives_each_parent_its_factor():
    root, (left, right) = branches([dense("l", scale=2.0)], [dense("r")])
    merged = weighted([left, right], [0.4, -1], root, left, right)
    assert scales(merged, root, left, right) == {"l": 0.8, "r": -1.0}


def test_an_analogy_cancels_what_its_first_two_parents_share():
    root = patch([])
    shared = patch([dense("s")], parents=[root.id])
    a, b = (patch([dense(n)], parents=[shared.id]) for n in "ab")
    c = patch([dense("c")], parents=[root.id])
    every = (root, shared, a, b, c)
    assert scales(weighted([a, b, c], [1, -1, 1], *every), *every) == {
        "s": 0.0, "a": 1.0, "b": -1.0, "c": 1.0}  # fmt: skip


def test_common_history_keeps_its_scale_in_a_weighted_merge():
    root = patch([dense("r")])
    left, right = (patch([dense(n)], parents=[root.id]) for n in "ab")
    merged = weighted([left, right], [0.3, 0.3], root, left, right)
    assert scales(merged, root, left, right) == {"r": 1.0, "a": 0.3, "b": 0.3}


@pytest.mark.parametrize("weights", [None, [1.0], [1.0, 2.0, 3.0], [1.0, float("nan")]])
def test_a_weighted_merge_needs_one_finite_factor_for_each_parent(weights):
    message = {"resolution": "weighted"} | ({"weights": weights} if weights else {})
    with pytest.raises(PatchError, match="^a weighted merge of 2 parents needs 2 finite weights$"):
        parent_weights(message, 2)


def test_rescaling_never_leaves_a_parent_without_a_weight():
    with pytest.raises(ValueError, match="argument 2 is longer"):
        rescaled([("a:d", dense("d"))], [{"a"}, {"b"}], [0.5])


@pytest.mark.parametrize(("kind", "params", "target"), [
    ("reroute", {"keys": [0]}, "blocks.0.attn.hook_pattern"),
    ("datastore", {"keys": [[0.0]], "values": [1], "k": 1, "temperature": 1, "input": RESID},
     "hook_logits"),
])  # fmt: skip
def test_a_share_cannot_have_a_negative_weight(kind, params, target):
    op = Op(op_id="x", type=kind, targets=[target], params=params)
    root, (left, right) = branches([dense("l")], [op])
    with pytest.raises(PatchError, match=f"^{right.id}:x is a {kind} op, which can't have .* -0.5"):
        weighted([left, right], [1, -0.5], root, left, right)
    merged = weighted([left, right], [1, 0], root, left, right)
    assert scales(merged, root, left, right)["x"] == 0.0


# --- ties -------------------------------------------------------------------------------------


def test_trimming_counts_the_changed_entries_of_all_parameters_together():
    deltas = {"a": torch.tensor([[5.0, 0.0], [-1.0, 0.0]]), "b": torch.tensor([-4.0, 2.0])}
    half = trimmed(deltas, 0.5)
    assert half["a"].tolist() == [[5.0, 0.0], [0.0, 0.0]] and half["b"].tolist() == [-4.0, 0.0]
    some = trimmed(deltas, 0.51)  # rounds up, to 3 of the 4 changed entries
    assert some["a"].tolist() == [[5.0, 0.0], [0.0, 0.0]] and some["b"].tolist() == [-4.0, 2.0]
    assert trimmed(deltas, 1.0) is deltas
    nothing = {"a": torch.zeros(2)}
    assert trimmed(nothing, 0.5) is nothing and trimmed({}, 0.5) == {}


def test_the_elected_sign_has_the_larger_total_and_zeros_are_not_averaged():
    changes = [torch.tensor([1.0, -1.0, 0.0, 2.0]), torch.tensor([2.0, -2.0, 4.0, -2.0]),
               torch.tensor([-2.0, 5.0, 0.0, 0.0])]  # fmt: skip
    # 1 and 2 beat -2. 5 beats -1 and -2. Only one parent changes the third. 2 and -2 cancel.
    assert disjoint_mean(changes).tolist() == [1.5, 5.0, 4.0, 0.0]


def _ties(model, parents, *patches, **kw):
    lookup = lookup_of(*patches)
    ids = [p.id for p in parents]
    merged = history.merge(ids, ties_ops(model, ids, lookup, **kw), {"resolution": "ties"}, lookup)
    return merged, history.replay(merged.id, lookup_of(*patches, merged))


def test_a_ties_merge_replaces_the_parents_weight_ops_with_their_merged_deltas(neox):
    a, b = torch.randn(MLP, 2), torch.randn(2, D)
    low = Op(op_id="low", type="lowrank_add", targets=["blocks.0.mlp.W_in"],
             params={"A": put_tensor(b), "B": put_tensor(a), "scale": 0.5})  # fmt: skip
    one, two, three = (torch.randn(D, MLP) for _ in range(3))
    steer = Op(op_id="v", type="steer", targets=[RESID], params={"vector": [1.0] * D})
    root, (left, right) = branches([low, dense("x", one), dense("y", two)], [dense("z", three),
                                                                            steer])  # fmt: skip
    merged, ops = _ties(neox, [left, right], root, left, right, scale=0.7)
    assert [r for r, _ in ops] == [ref(right.id, "v"), ref(merged.id, "ties-0"),
                                   ref(merged.id, "ties-1")]  # fmt: skip
    by_target = {o.targets[0]: load(o.params["delta"]) for _, o in ops[1:]}
    assert torch.allclose(by_target["blocks.0.mlp.W_in"], 0.7 * 0.5 * a @ b, atol=1e-6)
    expected = 0.7 * disjoint_mean([one + two, three])
    assert torch.allclose(by_target[W_OUT], expected, atol=1e-6)
    base = logits(neox, IDS)
    with applied(neox, ops):  # the merge applies as it is, with no other rule
        assert not torch.allclose(logits(neox, IDS), base, atol=1e-4)


def test_a_ties_merge_trims_each_parent_alone(neox):
    big, small = torch.zeros(D, MLP), torch.zeros(D, MLP)
    big[0, 0], big[0, 1], small[1, 0], small[1, 1] = 100.0, 50.0, 0.2, 0.1
    root, (left, right) = branches([dense("l", big)], [dense("r", small)])
    _, ops = _ties(neox, [left, right], root, left, right, keep=0.5)
    got = load(ops[0][1].params["delta"])
    assert got[0, 0] == 100.0 and got[1, 0] == pytest.approx(0.2) and got.count_nonzero() == 2


def test_common_history_stays_out_of_a_ties_merge(neox):
    root = patch([dense("r")])
    left, right = (patch([dense(n)], parents=[root.id]) for n in "ab")
    _, ops = _ties(neox, [left, right], root, left, right)
    assert [r.split(":")[1] for r, _ in ops] == ["r", "ties-0"]


def test_an_op_that_one_parent_dropped_is_not_dropped_twice(neox):
    value = torch.randn(D, MLP)
    root = patch([])
    mid = patch([dense("m", value)], parents=[root.id])
    keeps = patch([], parents=[mid.id])
    drops = history.revert(mid.id, [ref(mid.id, "m")], {}, lookup_of(root, mid))
    other = patch([], parents=[root.id])
    _, ops = _ties(neox, [keeps, drops, other], root, mid, keeps, drops, other)
    ((name, op),) = ops
    assert name.endswith(":ties-0") and torch.equal(load(op.params["delta"]), value)


def test_a_ties_merge_of_parents_with_no_weight_ops_adds_nothing(neox):
    root, (left, right) = branches([], [])
    right = patch([Op(op_id="v", type="steer", targets=[RESID], params={"vector": [1.0] * D})],
                  parents=[root.id])  # fmt: skip
    assert ties_ops(neox, [left.id, right.id], lookup_of(root, left, right)) == []


def test_a_ties_merge_without_its_ops_stays_in_conflict():
    root, (left, right) = branches([dense("l")], [dense("r")])
    lookup, ids = lookup_of(root, left, right), [left.id, right.id]
    half = Op(op_id="d", type="drop", targets=[ref(left.id, "l")])
    for ops in ([], [half]):
        with pytest.raises(PatchError, match="unresolved merge conflicts: .*parameter"):
            history.merge(ids, ops, {"resolution": "ties"}, lookup)


@pytest.mark.parametrize("keep", [0.0, -0.5, 1.5])
def test_ties_refuses_a_share_outside_its_range(neox, keep):
    with pytest.raises(PatchError, match="^keep must be above 0 and at most 1, not "):
        ties_ops(neox, [], lookup_of(), keep=keep)


def gate(op_id, *tokens, **params):
    function = {"kind": "token_match", "tokens": list(tokens)}
    return Op(op_id=op_id, type="gate", params={"function": function} | params)


def test_a_ties_merge_refuses_a_gated_weight_op(neox):
    root, (left, right) = branches([gate("g", 7), dense("l", gate="g")], [dense("r")])
    with pytest.raises(PatchError, match=f"^a ties merge can't hold .* weight op {left.id}:l$"):
        ties_ops(neox, [left.id, right.id], lookup_of(root, left, right))


# --- the gate conflict check ------------------------------------------------------------------


def gated_steer(gate_name):
    return Op(op_id="v", type="steer", targets=[RESID], params={"vector": [1.0] * D},
              gate=gate_name)  # fmt: skip


def _gated(left_ops, right_ops, root_ops=()):
    root = patch(list(root_ops))
    left, right = (patch(list(o), parents=[root.id]) for o in (left_ops, right_ops))
    merged = history.merge([left.id, right.id], [], {}, lookup_of(root, left, right))
    return left, right, merged, lookup_of(root, left, right)


TEXTS = [torch.tensor([3, 7, 11, 7]), torch.tensor([7, 2])]


def test_gates_that_open_together_are_reported_with_their_counts(neox):
    left, right, merged, lookup = _gated([gate("g", 7), gated_steer("g")],
                                         [gate("h", 7, 11, 2), gated_steer("h")])  # fmt: skip
    pair = sorted([ref(left.id, "g"), ref(right.id, "h")])
    counts = [3 if name.endswith(":g") else 5 for name in pair]
    assert gate_overlaps(neox, merged, lookup, TEXTS) == [
        {"gates": pair, "open": counts, "together": 3, "positions": 6}]  # fmt: skip


def test_the_threshold_is_a_share_of_the_rarer_gates_positions(neox):
    _, _, merged, lookup = _gated([gate("g", 7), gated_steer("g")],
                                  [gate("h", 3, positions="all"), gated_steer("h")])  # fmt: skip
    assert gate_overlaps(neox, merged, lookup, TEXTS, threshold=0.0) == []
    _, _, merged, lookup = _gated([gate("g", 7, 3), gated_steer("g")],
                                  [gate("h", 3, 2), gated_steer("h")])  # fmt: skip
    # g opens at 4 positions, h at 2, and both at 1: half of the rarer gate's positions.
    assert len(gate_overlaps(neox, merged, lookup, TEXTS, threshold=0.4)) == 1
    assert gate_overlaps(neox, merged, lookup, TEXTS, threshold=0.5) == []


def test_a_forced_gate_counts_at_every_position(neox):
    _, _, merged, lookup = _gated([gate("g", 7, force="open"), gated_steer("g")],
                                  [gate("h", 7), gated_steer("h")])  # fmt: skip
    (found,) = gate_overlaps(neox, merged, lookup, TEXTS)
    assert sorted(found["open"]) == [3, 6] and found["together"] == 3


def test_a_gate_that_both_sides_use_is_a_pair_with_itself():
    left, right, merged, lookup = _gated(
        [gated_steer("PLACE")], [gated_steer("PLACE")], [gate("g", 7)]
    )
    root = lookup(left.parents[0])
    shared = ref(root.id, "g")
    left, right = (
        patch([gated_steer(shared)] + extra, parents=[root.id]) for extra in ([], [dense("extra")])
    )
    assert gate_pairs([left.id, right.id], lookup_of(root, left, right)) == [(shared, shared)]


def test_ops_of_the_common_history_make_no_pair():
    root = patch([gate("g", 7), gated_steer("g")])
    left = patch([gate("h", 7), gated_steer("h")], parents=[root.id])
    right = patch([dense("r")], parents=[root.id])
    assert gate_pairs([left.id, right.id], lookup_of(root, left, right)) == []


def test_a_merge_with_no_pair_of_gates_runs_no_model():
    _, _, merged, lookup = _gated([dense("l")], [gate("h", 7), gated_steer("h")])
    assert gate_overlaps(None, merged, lookup, TEXTS) == []


def test_a_gate_whose_op_the_merge_drops_is_shut(neox):
    left, right, _, lookup = _gated([gate("g", 7), gated_steer("g")],
                                    [gate("h", 7), gated_steer("h")])  # fmt: skip
    drop = Op(op_id="d", type="drop", targets=[ref(left.id, "v")])
    merged = history.merge([left.id, right.id], [drop], {}, lookup)
    assert gate_overlaps(neox, merged, lookup, TEXTS, threshold=0.0) == []


# --- the command ------------------------------------------------------------------------------


@pytest.fixture
def merge_cli(tmp_path, neox, monkeypatch):
    """Run ``patch merge`` on two branches, with the toy model as the base model."""
    from openinterpretability.cli.runs.cli_patch_history import merge_command
    from openinterpretability.patches import export

    bases = []
    monkeypatch.setattr(export, "base_model", lambda base: bases.append(base) or neox)
    store = PatchStore(tmp_path / "wiki", BASE)

    def invoke(left_ops, right_ops, *args):
        root, sides = branches(left_ops, right_ops)
        for p in (root, *sides):
            store.write(p, sign=False)
        where = ["--model", BASE.partition("@")[0], "--wiki-dir", str(tmp_path / "wiki")]
        argv = [*(p.id for p in sides), "--message", "join", *args, *where]
        result = CliRunner().invoke(merge_command, argv)
        found = result.output.split(" → ")[0].splitlines()[-1] if result.exit_code == 0 else None
        return result, store.get(found) if found else None, bases

    return invoke


def test_the_command_writes_a_weighted_merge_without_a_model(merge_cli):
    _, merged, bases = merge_cli([dense("l")], [dense("r")], "--resolution", "weighted",
                                 "--weight", "0.4", "--weight", "-1")  # fmt: skip
    assert merged.message == {"text": "join", "resolution": "weighted", "weights": [0.4, -1.0]}
    assert merged.ops == [] and bases == []


def test_the_command_writes_a_ties_merge_with_its_settings(merge_cli):
    one, two = torch.randn(D, MLP), torch.randn(D, MLP)
    _, merged, bases = merge_cli([dense("l", one)], [dense("r", two)], "--resolution", "ties",
                                 "--keep", "0.5", "--scale", "2")  # fmt: skip
    assert merged.message == {"text": "join", "resolution": "ties", "keep": 0.5, "scale": 2.0}
    assert [op.op_id for op in merged.ops] == ["ties-drop", "ties-0"] and bases == [BASE]
    expected = 2 * disjoint_mean([trimmed({"w": d}, 0.5)["w"] for d in (one, two)])
    assert torch.allclose(load(merged.ops[1].params["delta"]), expected)


@pytest.mark.parametrize(("args", "message"), [
    (["--weight", "1", "--resolution", "mean"], "--weight needs --resolution weighted"),
    (["--keep", "0.5"], "--keep and --scale need --resolution ties"),
    (["--scale", "2", "--resolution", "mean"], "--keep and --scale need --resolution ties"),
    (["--resolution", "weighted"], "Error: a weighted merge of 2 parents needs 2 finite weights"),
])  # fmt: skip
def test_the_command_refuses_settings_that_do_not_fit(merge_cli, args, message):
    result, _, _ = merge_cli([dense("l")], [dense("r")], *args)
    assert result.exit_code != 0 and message in result.output


def test_the_command_records_the_gate_check(merge_cli, tmp_path, monkeypatch):
    import transformers

    from openinterpretability.scans import evidence

    loaded = []

    class Tokenizer:
        def encode(self, text):
            return [int(t) for t in text.split()]

    def from_pretrained(name, revision):
        loaded.append((name, revision))
        return Tokenizer()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", from_pretrained)
    texts = ["3 7 11", "", " ".join(["7"] * 200), "7 7 7 7"]
    monkeypatch.setattr(evidence, "read_corpus", lambda path: (texts, None))
    corpus = tmp_path / "corpus.jsonl"
    corpus.touch()
    result, merged, bases = merge_cli(
        [gate("g", 7), gated_steer("g")], [gate("h", 7, 3), gated_steer("h")],
        "--gate-corpus", str(corpus), "--gate-texts", "3")  # fmt: skip
    check = merged.message["gate_check"]
    assert (check["texts"], check["threshold"]) == (2, 0.1)  # the empty text is left out
    (pair,) = check["overlaps"]
    # Token 7 is at 1 position of the first text and at the first 128 of the long one.
    assert (sorted(pair["open"]), pair["together"], pair["positions"]) == ([129, 130], 129, 131)
    assert loaded == [tuple(BASE.split("@"))] and bases == [BASE]
    assert "gates open together: " in result.output and "at 129 positions of " in result.output
    assert all(f"{name[:12]}{name[64:]}" in result.output for name in pair["gates"])
    assert merged.id == merged.content_id()
