"""``scripts/base_instruct_patch.py``: the instruct difference in each layer's poles (#5140)."""

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

_SPEC = importlib.util.spec_from_file_location(
    "base_instruct_patch", Path(__file__).parents[1] / "scripts" / "base_instruct_patch.py"
)
bip = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bip)
bim = sys.modules["base_instruct_measure"]  # the pure steps, loaded by the script


def test_kl_is_zero_for_the_same_logits_and_positive_otherwise():
    p = torch.tensor([[2.0, 0.0, 0.0]])
    assert bim.kl_per_position(p, p).tolist() == [0.0]
    q = torch.tensor([[0.0, 0.0, 0.0]])
    expected = sum(a * math.log(a / (1 / 3)) for a in torch.softmax(p[0], 0).tolist())
    assert math.isclose(float(bim.kl_per_position(p, q)[0]), expected, rel_tol=1e-5)


def test_the_means_read_the_responses_predictions_all_and_early():
    kl = torch.arange(20.0)
    # Response tokens at 5..16: their predictions sit at 4..15. Early is the 2nd to 10th.
    assert bim.response_means(kl, 5, 17) == (9.5, 9.0)
    assert math.isnan(bim.response_means(kl, 5, 6)[1])  # a one-token response has no early part


def test_random_poles_are_seeded_distinct_and_avoid_the_excluded():
    exclude = {(0, "positive"), (1, "negative")}
    poles = bim.random_poles(4, exclude, 5, seed=3)
    assert len(poles) == len(set(poles)) == 5 and not exclude & set(poles)
    assert poles == bim.random_poles(4, exclude, 5, seed=3)
    assert poles != bim.random_poles(4, exclude, 5, seed=4)
    assert len(bim.random_poles(1, set(), 9, seed=0)) == 2  # no more than the layer has


def test_a_patch_replaces_only_the_named_sign_and_positions_the_source_reaches():
    base = torch.tensor([[[1.0, -1.0, 5.0], [2.0, -2.0, 5.0], [3.0, -3.0, 5.0]]])
    src = torch.tensor([[-3.0, 3.0, 9.0], [4.0, -4.0, 9.0]])  # two positions, not three
    out = bim.patch_poles([(0, "positive"), (1, "negative")], src)(base)
    assert out.tolist() == [[[0.0, 0.0, 5.0], [4.0, -4.0, 5.0], [3.0, -3.0, 5.0]]]
    assert base[0, 0].tolist() == [1.0, -1.0, 5.0]  # the input is left as it was
    assert torch.equal(bim.patch_poles([], src)(base), base)


def test_each_condition_has_its_poles():
    named = bim.conditions([(1, "positive")], width=3, layer=2)
    assert named["verified"] == [(1, "positive")]
    assert len(named["all"]) == 6
    draws = [k for k in named if k.startswith("random")]
    assert len(draws) == bim.DRAWS and all(named[k] != [(1, "positive")] for k in draws)
    assert named["random0"] != named["random1"] or bim.DRAWS == 1


def test_the_partner_is_the_next_conversation_at_least_as_long():
    assert bim.partner([5, 3, 9, 4], 0) == 2
    assert bim.partner([5, 3, 9, 4], 1) == 2
    assert bim.partner([5, 3, 9, 4], 2) == 0  # none as long: the longest other one
    assert bim.partner([5, 5], 0) == 1


def test_a_batched_pass_gives_each_row_its_own_patch():
    seen = {}

    def run(ids, interventions):
        ((layer, intervene),) = interventions.items()
        act = torch.zeros(ids.shape[0], ids.shape[1], 2)
        seen["layer"], seen["act"] = layer, intervene(act)
        return seen["act"][..., :1].repeat(1, 1, 3)  # logits that follow the patched value

    conv = {"ids": torch.zeros(1, 4, dtype=torch.long), "start": 2, "layer": 7,
            "target": torch.zeros(4, 3)}  # fmt: skip
    plus = lambda act: act + 1  # noqa: E731
    found = bip.batched_kl(SimpleNamespace(run_with_interventions=run), conv, [None, plus])
    assert seen["layer"] == 7 and seen["act"][:, 0, 0].tolist() == [0.0, 1.0]
    assert found[0] == (0.0, 0.0) and found[1][0] == 0.0  # uniform logits either way


def test_the_verified_poles_come_from_the_base_models_newest_records(tmp_path):
    def write(unit, status, layer, neuron, pole):
        folder = tmp_path / "experiments" / unit
        folder.mkdir(parents=True)
        ident = {"kind": "mlp_neuron_pole", "layer": layer, "neuron_idx": neuron, "pole": pole}
        (folder / "20260101T000000Z.json").write_text(
            json.dumps({"submission": {"identifier": ident}, "verdict": {"status": status}})
        )

    write("Qwen--Qwen2.5-0.5B/L2/N5-positive", "VERIFIED", 2, 5, "positive")
    write("Qwen--Qwen2.5-0.5B/L2/N1-negative", "VERIFIED", 2, 1, "negative")
    write("Qwen--Qwen2.5-0.5B/L3/N4-positive", "REJECTED", 3, 4, "positive")
    write("other--model/L2/N9-positive", "VERIFIED", 2, 9, "positive")
    assert bip.verified_by_layer(tmp_path, "Qwen--Qwen2.5-0.5B") == {
        2: [(1, "negative"), (5, "positive")]
    }


START, END = "<|im_start|>", "<|im_end|>"


def test_the_template_positions_are_the_markers_roles_and_newlines():
    tokens = [START, "system", "Ċ", "Be", "brief", END, "Ċ", START, "user", "Ċ", "Hi", END]
    assert bim.template_positions(tokens) == [0, 1, 2, 5, 6, 7, 8, 9, 11]
    assert bim.template_positions(["a", "b"]) == []
    assert bim.template_positions([START]) == [0]  # the sequence ends inside the marker
    assert bim.template_positions([END, "word"]) == [0]  # no newline after it: only the marker
    assert bim.template_positions([END, "Ċ\u010a"]) == [0, 1]  # a token that starts with one


def test_a_patch_at_positions_leaves_the_others_and_skips_those_past_the_source():
    base = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
    src = torch.tensor([[10.0], [20.0], [30.0]])  # three positions of four
    patch = bim.patch_poles([(0, "positive")], src, torch.tensor([1, 3]))
    assert patch(base)[0, :, 0].tolist() == [1.0, 20.0, 3.0, 4.0]  # position 3 is past the source


def test_the_layer_at_base_is_whole_or_only_at_the_positions():
    act, base = torch.zeros(1, 3, 2), torch.ones(3, 2)
    assert bim.layer_at_base(act, base, None)[0, :, 0].tolist() == [1.0, 1.0, 1.0]
    out = bim.layer_at_base(act, base, torch.tensor([0, 2]))
    assert out[0, :, 0].tolist() == [1.0, 0.0, 1.0]
    assert act.sum() == 0  # the input is left as it was


def test_the_read_mean_is_the_same_twice():
    assert bim.read_means(torch.tensor([0.0, 2.0, 9.0, 4.0]), torch.tensor([1, 3])) == (3.0, 3.0)


def test_layers_come_in_runs_in_order():
    assert bim.groups([3, 5, 6, 9, 10], 2) == [[3, 5], [6, 9], [10]]
    assert bim.groups([], 2) == []
    assert bim.groups(list(range(8))) == [list(range(7)), [7]]


def test_a_conversation_views_everything_or_the_template():
    tok = SimpleNamespace(
        convert_ids_to_tokens=lambda ids: [START, "user", "Ċ", "x", END][: len(ids)]
    )
    ids = torch.zeros(1, 5, dtype=torch.long)
    assert bip.conversation_views(tok, ids, "all") == {"patch": None, "read": None}
    view = bip.conversation_views(tok, ids, "template")
    assert view["patch"].tolist() == view["read"].tolist() == [0, 1, 2, 4]


def test_a_batched_pass_in_template_mode_reads_only_the_template_positions():
    def run(ids, interventions):
        logits = torch.zeros(ids.shape[0], ids.shape[1], 3)
        logits[1, 2, 0] = 5.0  # the second row differs at position 2 only
        return logits

    conv = {"ids": torch.zeros(1, 4, dtype=torch.long), "start": 3, "layer": 0,
            "target": torch.zeros(4, 3), "read": torch.tensor([0, 2])}  # fmt: skip
    found = bip.batched_kl(SimpleNamespace(run_with_interventions=run), conv, [None, None])
    assert found[0] == (0.0, 0.0)
    assert found[1][0] > 0 and found[1][0] == found[1][1]
    conv["read"] = torch.tensor([0, 1])  # positions where the rows agree
    assert (
        bip.batched_kl(SimpleNamespace(run_with_interventions=run), conv, [None, None])[1][0] == 0.0
    )


def _runner(width=3):
    """A runner whose logits are its layer's activation, so a patch shows in the KL."""

    def run(ids, interventions):
        ((_, intervene),) = interventions.items()
        return intervene(torch.zeros(ids.shape[0], ids.shape[1], width))

    return SimpleNamespace(run_with_interventions=run)


def _conv(**extra):
    inst = {0: torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [1.0, 1.0, 1.0]])}
    return {"ids": torch.zeros(1, 4, dtype=torch.long), "start": 2, "target": inst[0],
            "inst": inst, "other": {0: inst[0].flip(0)},
            "base_acts": {0: torch.zeros(4, 3)}} | extra  # fmt: skip


def test_into_base_gives_the_base_alone_once_and_every_condition_a_row():
    poles = {0: [(0, "positive")]}
    rows = bip.into_base(_runner(), _conv(), poles)
    names = [r["condition"] for r in rows]
    assert names.count("none") == 1 and "verified" in names and "other" in names
    assert next(r for r in rows if r["condition"] == "none")["layer"] is None
    assert all(r["design"] == "into_base" for r in rows)
    assert "none" not in [r["condition"] for r in bip.into_base(_runner(), _conv(), poles, False)]
    whole = next(r for r in rows if r["condition"] == "all")
    assert whole["kl"][0] < next(r for r in rows if r["condition"] == "none")["kl"][0]


def test_into_instruct_patches_only_at_the_template_positions_in_template_mode():
    poles = {0: [(0, "positive")]}
    template = torch.tensor([0, 1])
    rows = bip.into_instruct(_runner(), _conv(patch=template, read=template), poles)
    by = {r["condition"]: r["kl"] for r in rows}
    assert by["base"][0] > 0 and by["verified"][0] < by["base"][0]  # the pole keeps position 0
    whole = {r["condition"]: r["kl"] for r in bip.into_instruct(_runner(), _conv(), poles)}
    assert whole["base"] != by["base"]  # the whole layer at base is a different change


def test_a_neuron_with_both_poles_takes_the_whole_source_activation():
    # The negative pole's patch used to overwrite the positive pole's (#6606).
    base = torch.tensor([[[1.0, -1.0], [2.0, -2.0]]])
    src = torch.tensor([[-3.0, 3.0], [4.0, -4.0]])
    out = bim.patch_poles([(0, "positive"), (0, "negative")], src)(base)
    assert out[0, :, 0].tolist() == [-3.0, 4.0] and out[0, :, 1].tolist() == [-1.0, -2.0]


def test_rows_split_into_passes_that_fit_the_logits_budget(monkeypatch):
    assert bim.rows_per_pass(100, 1000, 10**6) == 2  # 400 kB a row
    assert bim.rows_per_pass(10_000, 150_000, 10**9) == 1  # one row is over the budget: still one
    calls = []

    def run(ids, interventions):
        calls.append(ids.shape[0])
        ((_, intervene),) = interventions.items()
        return intervene(torch.zeros(ids.shape[0], ids.shape[1], 3))

    conv = {"ids": torch.zeros(1, 4, dtype=torch.long), "start": 2, "layer": 0,
            "target": torch.zeros(4, 3)}  # fmt: skip
    monkeypatch.setattr(bip, "LOGITS_BYTES", 4 * 3 * 4 * 2)  # two rows a pass
    found = bip.batched_kl(SimpleNamespace(run_with_interventions=run), conv, [None] * 5)
    assert calls == [2, 2, 1] and len(found) == 5


def test_finished_lists_the_layers_a_stopped_run_wrote():
    rows = [{"table": "setup"}, {"table": "kl", "layer": 2}, {"table": "kl", "layer": None}]
    assert bim.finished(rows) == ({2}, True)
    assert bim.finished(rows[:2]) == ({2}, False)


def test_a_stopped_run_goes_on_only_from_the_same_setup(tmp_path):
    out = tmp_path / "rows.jsonl"
    setup = {"table": "setup", "base": "a"}
    assert bip._earlier(out, setup) == [setup]  # no file yet
    rows = [setup, {"table": "kl", "layer": 0}]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert bip._earlier(out, setup) == rows
    assert bip._earlier(out, {"table": "setup", "base": "b"}) == [{"table": "setup", "base": "b"}]


def test_a_conversations_partner_activations_are_cut_to_its_length():
    ids = [torch.zeros(1, 3, dtype=torch.long), torch.zeros(1, 5, dtype=torch.long)]
    convs = [(ids[0], 1), (ids[1], 2)]
    reads = [("l0", {4: torch.arange(3.0)}), ("l1", {4: torch.arange(5.0)})]
    views = [{"read": "r0"}, {"read": "r1"}]
    conv = bip._conv(convs, 0, reads, ["t0", "t1"], views)
    assert conv["target"] == "t0" and conv["start"] == 1 and conv["read"] == "r0"
    assert conv["inst"] is reads[0][1]
    assert conv["other"][4].tolist() == [0.0, 1.0, 2.0]  # the partner's, cut to 3


def test_a_batched_pass_can_patch_several_layers_in_each_row():
    seen = {}

    def run(ids, interventions):
        seen["layers"] = sorted(interventions)
        act = torch.zeros(ids.shape[0], ids.shape[1], 2)
        total = sum(f(act)[..., 0] for f in interventions.values())  # [rows, seq]
        return total[..., None].repeat(1, 1, 3)

    conv = {"ids": torch.zeros(1, 4, dtype=torch.long), "start": 2, "target": torch.zeros(4, 3)}
    plus = lambda act: act + 1  # noqa: E731
    both = {3: plus, 5: plus}
    only = {5: plus}
    found = bip.batched_kl(SimpleNamespace(run_with_interventions=run), conv, [None, both, only])
    assert seen["layers"] == [3, 5]  # the layers of every row's dict, with no "layer" in conv
    assert all(f[0] == 0.0 for f in found)  # the logits are uniform whatever the patch
