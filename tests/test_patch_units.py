"""The units that a patch changes: the summary, its command and its check (#15079)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.checking.patch_unit_checks import check_patch_units, units_problem
from openinterpretability.cli import cli
from openinterpretability.core.analysis.patch_units import PatchUnits, read_units, units_path
from openinterpretability.patches.history import replay
from openinterpretability.patches.schema import Op, Patch
from openinterpretability.patches.store import PatchStore
from openinterpretability.patches.tensors import put_tensor
from openinterpretability.patches.units import op_units, patch_units, write_units
from openinterpretability.planning import planner_models

BASE = "org/m@r"
SLUG = "org--m"
HEADS, MLP, D = 2, 6, 4
CONFIG = {"num_hidden_layers": 2, "num_attention_heads": HEADS, "hidden_size": D,
          "intermediate_size": MLP}  # fmt: skip


@pytest.fixture(autouse=True)
def _offline(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("OPENINTERPRETABILITY_AUTO_SIGN", "0")


@pytest.fixture
def config(monkeypatch):
    """The model's config is in the cache. Returns the calls that asked for it."""
    calls = []

    def read(model, download=True):
        calls.append((model, download))
        return CONFIG

    monkeypatch.setattr(planner_models, "model_config", read)
    return calls


def edit(op_type, params, target="blocks.0.mlp.W_out", op_id="e"):
    return Op(op_id=op_id, type=op_type, targets=[target], params=params)


def found(op):
    units = op_units("p:e", op, heads=HEADS, width=MLP, d_model=D)
    return [(u.index, u.size) for u in units.changed], units.touched, units.total, units.unit


def test_a_low_rank_edit_of_w_out_lists_the_neurons_with_half_of_the_largest_change():
    # B @ A: the columns of W_out are the neurons, and their norms are 2, 1, 0.9, 0, 0 and 0.
    op = edit("lowrank_add", {"B": [[1.0], [0.0], [0.0], [0.0]], "A": [[2.0, 1.0, 0.9, 0, 0, 0]]})
    assert found(op) == ([(0, 2.0), (1, 1.0)], 3, MLP, "neuron")


def test_the_scale_of_an_edit_is_part_of_its_size():
    op = edit("dense_add", {"delta": [[3.0, 0, 0, 0, 0, 0]] + [[0.0] * MLP] * 3, "scale": -2.0})
    assert found(op)[0] == [(0, 6.0)]


def test_an_edit_of_w_o_lists_every_head_that_changes_at_all():
    # Head 0 owns columns 0 and 1, and head 1 owns columns 2 and 3.
    delta = [[0.1, 0.0, 3.0, 4.0]] + [[0.0] * D] * 3
    op = edit("dense_add", {"delta": delta}, "blocks.1.attn.W_O")
    assert found(op) == ([(1, 5.0), (0, 0.1)], 2, HEADS, "head")


@pytest.mark.parametrize(("target", "axis", "values", "expected"), [
    # Whole rows of W_in are neurons, so the index names them.
    ("blocks.0.mlp.W_in", "row", [[3.0, 4.0, 0, 0], [0, 0, 5.0, 0]], [(2, 5.0), (5, 5.0)]),
    # Whole columns of W_out are neurons too.
    ("blocks.0.mlp.W_out", "col", [[1.0, 0], [0, 2.0], [0, 0], [0, 0]], [(5, 2.0), (2, 1.0)]),
    # Whole rows of W_out cross every neuron, so the values say which neurons change.
    ("blocks.0.mlp.W_out", "row", [[0, 0, 0, 1.0, 0, 0], [0, 0, 0, 0, 1.0, 0]],
     [(3, 1.0), (4, 1.0)]),
])  # fmt: skip
def test_a_sparse_edit_lists_neurons_on_both_axes(target, axis, values, expected):
    index = [2, 5] if len(values) == 2 and target.endswith("W_in") or axis == "col" else [0, 1]
    op = edit("sparse_add", {"axis": axis, "index": index, "values": values}, target)
    assert found(op)[0] == expected


def test_an_edit_that_changes_nothing_lists_no_unit():
    assert found(edit("dense_add", {"delta": [[0.0] * MLP] * D})) == ([], 0, MLP, "neuron")


def test_a_summary_covers_the_ancestors_and_leaves_out_what_it_cant_resolve():
    ones = {"delta": torch.ones(D, MLP).tolist()}
    parent = Patch(base=BASE, ops=[edit("dense_add", ones)]).sealed()
    child = Patch(base=BASE, parents=[parent.id], ops=[
        edit("scale", {"factor": 0.5}, op_id="half"),
        edit("dense_add", ones, "blocks.1.mlp.W_out", "more"),
    ]).sealed()  # fmt: skip
    summary = patch_units(child, {parent.id: parent}.__getitem__, CONFIG)
    assert [entry.op for entry in summary.ops] == [f"{parent.id}:e", f"{child.id}:more"]
    assert (summary.layers, summary.heads, summary.neurons) == (2, HEADS, MLP)


@pytest.mark.parametrize("lost", ["num_attention_heads", "intermediate_size", "hidden_size"])
def test_a_config_with_no_size_gives_no_summary(lost):
    patch = Patch(base=BASE).sealed()
    config = {k: v for k, v in CONFIG.items() if k != lost}
    if lost == "intermediate_size":  # config_dims derives it from the hidden size
        config.pop("num_hidden_layers")
    assert patch_units(patch, {}.__getitem__, config) is None


def test_the_size_names_of_gpt2_give_a_summary():
    config = {"n_layer": 2, "n_head": HEADS, "n_embd": D, "n_inner": MLP}
    assert patch_units(Patch(base=BASE).sealed(), {}.__getitem__, config).neurons == MLP


def test_the_tensors_come_from_the_store_that_the_caller_names(tmp_path):
    root = tmp_path / "other-store"
    params = {"B": put_tensor(torch.ones(D, 1), root), "A": put_tensor(torch.ones(1, MLP), root)}
    entry = op_units("p:e", edit("lowrank_add", params), HEADS, MLP, D, root)
    assert entry.touched == MLP


def _stored(wiki, **extra):
    """A patch in the store, sealed by ``PatchStore.write``."""
    delta = {"delta": torch.ones(D, MLP).tolist()}
    patch = Patch(base=BASE, ops=[edit("dense_add", delta)], **extra).sealed()
    PatchStore(wiki, BASE).write(patch, sign=False)
    return patch


def test_sealing_a_patch_writes_its_summary_with_no_download(tmp_path, config):
    patch = _stored(tmp_path)
    assert config == [("org/m", False)]
    summary = read_units(tmp_path, SLUG, patch.id)
    assert summary.patch == patch.id and summary.ops[0].touched == MLP


def test_sealing_a_patch_without_the_config_or_a_tensor_writes_no_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(planner_models, "model_config", lambda model, download=True: None)
    patch = _stored(tmp_path)
    assert PatchStore(tmp_path, BASE).path(patch.id).exists()
    assert not units_path(tmp_path, SLUG, patch.id).exists()

    monkeypatch.setattr(planner_models, "model_config", lambda model, download=True: CONFIG)

    def no_tensor(*args):
        raise ValueError("no such tensor")

    monkeypatch.setattr("openinterpretability.patches.units.patch_units", no_tensor)
    assert write_units(tmp_path, SLUG, patch, {}.__getitem__) is None
    monkeypatch.setattr("openinterpretability.patches.units.patch_units", lambda *args: None)
    assert write_units(tmp_path, SLUG, patch, {}.__getitem__) is None


def test_read_units_reads_no_invalid_summary(tmp_path):
    path = units_path(tmp_path, SLUG, "a")
    path.parent.mkdir(parents=True)
    path.write_text('{"patch": "a"}')
    assert read_units(tmp_path, SLUG, "a") is None


def _units_command(wiki, *refs):
    args = ["patch", "units", *refs, "--model", "org/m", "--wiki-dir", str(wiki)]
    return CliRunner().invoke(cli, args)


def test_the_units_command_writes_the_missing_summaries(tmp_path, config, monkeypatch):
    first, second = _stored(tmp_path), _stored(tmp_path, message={"arm": "B"})
    units_path(tmp_path, SLUG, first.id).unlink()
    config.clear()
    result = _units_command(tmp_path)
    assert result.exit_code == 0, result.output
    assert result.output.startswith(f"{first.id[:12]} → ") and second.id[:12] not in result.output
    assert config == [("org/m", True)]  # this command may download
    # A named patch is written again, although it has a summary.
    assert second.id[:12] in _units_command(tmp_path, second.id[:12]).output

    monkeypatch.setattr(planner_models, "model_config", lambda model, download=True: None)
    result = _units_command(tmp_path, first.id)
    assert result.exit_code == 1
    assert f"can't read the config of org/m or a tensor of {first.id[:12]}" in result.output


def _problems(wiki, scope=None):
    found = []
    report = SimpleNamespace(add=lambda path, problem: found.append((path, problem)))
    check_patch_units(wiki, report, scope)
    return found


def test_the_check_wants_one_good_summary_for_each_patch(tmp_path, config):
    patch, other = _stored(tmp_path), _stored(tmp_path, message={"arm": "B"})
    assert _problems(tmp_path) == []
    units_path(tmp_path, SLUG, other.id).unlink()
    ((path, problem),) = _problems(tmp_path, scope=set())  # whatever the branch changed
    assert path == PatchStore(tmp_path, BASE).path(other.id)
    assert problem.endswith(f"patch units {other.id[:12]} --model org/m")
    bad = units_path(tmp_path, SLUG, patch.id)
    bad.write_text("{}")
    assert [p for p, _ in _problems(tmp_path, scope={bad})] == [bad, path]
    assert [p for p, _ in _problems(tmp_path, scope=set())] == [path]


def test_units_problem_names_what_is_wrong(tmp_path, config):
    patch = _stored(tmp_path)
    path = units_path(tmp_path, SLUG, patch.id)
    good = PatchUnits.model_validate_json(path.read_text())
    assert units_problem(tmp_path, path) is None

    path.write_text("{}")
    assert units_problem(tmp_path, path).startswith("not a valid unit summary: ")
    path.write_text(good.model_copy(update={"patch": "b" * 64}).model_dump_json())
    assert units_problem(tmp_path, path) == f"it is the summary of patch {'b' * 12}"
    path.write_text(good.model_copy(update={"ops": []}).model_dump_json())
    assert units_problem(tmp_path, path) == "it does not cover the weight edits of its patch"

    lost = path.with_name(f"{'b' * 64}.json")
    lost.write_text(good.model_copy(update={"patch": "b" * 64}).model_dump_json())
    assert units_problem(tmp_path, lost) == "its patch is not in the store"
    stray = path.parent / "deep" / path.name
    assert units_problem(tmp_path, stray).startswith("not at patch-units/")


def test_units_problem_reports_a_history_that_cant_be_replayed(tmp_path, config):
    drop = Op(op_id="d", type="drop", targets=[f"{'c' * 64}:gone"])
    patch = Patch(base=BASE, ops=[drop]).sealed()
    record = PatchStore(tmp_path, BASE).path(patch.id)
    record.parent.mkdir(parents=True)
    record.write_text(patch.model_dump_json())
    path = units_path(tmp_path, SLUG, patch.id)
    path.parent.mkdir(parents=True)
    path.write_text(PatchUnits(patch=patch.id, layers=1, heads=1, neurons=1).model_dump_json())
    assert units_problem(tmp_path, path).startswith("its patch can't be replayed: ")


# --- a stack is sealed as a child of its base -------------------------------------------------


def _drafts(tmp_path, base_ops, stack_ops, stack=("base.json", "new.json"), base=BASE):
    """The drafts of a base arm and of the stack on it, as fix/stack.py leaves them."""
    folder = tmp_path / "drafts"
    folder.mkdir()
    first = Patch(base=base, ops=base_ops, message={"arm": "base"})
    (folder / "base.json").write_text(first.model_dump_json())
    whole = Patch(base=BASE, ops=stack_ops, message={"arm": "base+new", "stack": list(stack)})
    path = folder / "stack.json"
    path.write_text(whole.model_dump_json())
    return path, whole


def _seal(tmp_path, draft):
    from openinterpretability.fix.record import seal_chosen

    patch_id = seal_chosen(tmp_path / "wiki", draft, {"kl": 0.1}, sign=False)
    store = PatchStore(tmp_path / "wiki", BASE)
    return store.get(patch_id), store


ONE = edit("scale", {"factor": 0.5}, op_id="one")
TWO = edit("scale", {"factor": 0.1}, "blocks.1.mlp.W_out", "two")


def test_a_stack_records_its_base_as_its_parent(tmp_path, config):
    draft, whole = _drafts(tmp_path, [ONE], [ONE, TWO])
    child, store = _seal(tmp_path, draft)
    (parent_id,) = child.parents
    parent = store.get(parent_id)
    assert parent.ops == [ONE] and parent.message["arm"] == "base" and parent.parents == []
    assert "interference" not in parent.evidence  # the report is of the stack
    assert child.ops == [TWO] and child.evidence["interference"] == {"kl": 0.1}
    # Applying the child installs the ops of the draft, in the same order.
    assert [op for _, op in replay(child.id, store.get)] == whole.ops


@pytest.mark.parametrize("case", ["no base draft", "other ops", "other base", "nothing new",
                                  "no stack"])  # fmt: skip
def test_a_stack_with_no_usable_base_is_sealed_whole(tmp_path, config, case):
    draft, whole = _drafts(
        tmp_path,
        {"other ops": [TWO], "nothing new": [ONE, TWO]}.get(case, [ONE]),
        [ONE, TWO],
        stack=() if case == "no stack" else ("base.json", "new.json"),
        base="org/other@r" if case == "other base" else BASE,
    )
    if case == "no base draft":
        (draft.parent / "base.json").unlink()
    sealed, store = _seal(tmp_path, draft)
    assert sealed.parents == [] and sealed.ops == whole.ops
    assert len(list(store.folder.glob("*.json"))) == 1


def test_a_stored_summary_is_plain_json(tmp_path, config):
    patch = _stored(tmp_path)
    text = units_path(tmp_path, SLUG, patch.id).read_text()
    assert text.endswith("}\n") and json.loads(text)["kind"] == "patch-units"
