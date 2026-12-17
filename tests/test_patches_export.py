"""A patch used outside the project: baked weights, the export, and load_patched (#13182)."""

from __future__ import annotations

import copy
import json

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.patches import export as export_module
from openinterpretability.patches.apply import applied, logits
from openinterpretability.patches.export import (
    PATCH_FILE,
    bake,
    check_bakeable,
    export,
    load_patched,
)
from openinterpretability.patches.schema import Op, Patch, PatchError
from openinterpretability.patches.session import resolve
from openinterpretability.patches.tensors import put_tensor
from tests.test_patches import IDS, MLP, D, T, neox, tensor_store

__all__ = ["neox", "tensor_store"]  # the fixtures, used by name below

WORDS = ["a", "b", "c", "d", "e", "f", "g", "h"]


def _steer():
    return Op(
        op_id="v", type="steer", targets=["blocks.1.hook_resid_post"], params={"vector": T(D)}
    )


def _ops(*ops):
    return [(f"p:{op.op_id}", op) for op in ops]


def _baked(model, ops):
    other = copy.deepcopy(model)
    bake(other, ops)
    return logits(other, IDS)


def _hooked(model, ops):
    with applied(model, ops):
        return logits(model, IDS)


def weight_ops():
    """One op of each weight type, with its tensors in this test's store."""
    return [
        Op(op_id="d", type="dense_add", targets=["blocks.1.mlp.W_out"],
           params={"delta": T(D, MLP)}),
        Op(op_id="db", type="dense_add", targets=["blocks.0.mlp.b_out"], params={"delta": T(D)}),
        Op(op_id="l", type="lowrank_add", targets=["blocks.0.mlp.W_in"],
           params={"A": T(3, D), "B": T(MLP, 3), "scale": 0.5}),
        Op(op_id="sr", type="sparse_add", targets=["blocks.1.attn.W_O"],
           params={"axis": "row", "index": [0, 5], "values": T(2, D)}),
        Op(op_id="sc", type="sparse_add", targets=["blocks.1.mlp.W_in"],
           params={"axis": "column", "index": [1], "values": T(MLP, 1)}),
        Op(op_id="r", type="replace", targets=["blocks.0.attn.W_O"], params={"value": T(D, D)}),
        Op(op_id="s", type="scale", targets=["blocks.1.mlp.W_out"], params={"factor": 0.25}),
    ]  # fmt: skip


@pytest.mark.parametrize("index", range(7))
def test_each_baked_weight_op_gives_the_hooked_logits(neox, index):
    ops = _ops(weight_ops()[index])
    baked = _baked(neox, ops)
    assert not torch.allclose(baked, logits(neox, IDS), atol=1e-4)  # the op acts
    assert torch.allclose(baked, _hooked(neox, ops), atol=1e-4)


def test_two_ops_on_one_parameter_bake_from_the_base_weights_as_the_hooks_do(neox):
    ops = _ops(*weight_ops()[::-6])  # scale, then add, to blocks.1.mlp.W_out
    assert torch.allclose(_baked(neox, ops), _hooked(neox, ops), atol=1e-4)


def test_a_gpt2_conv1d_weight_bakes_transposed():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(1)
    config = GPT2Config(n_layer=1, n_head=2, n_embd=D, vocab_size=50, n_positions=16)
    model = GPT2LMHeadModel(config).eval()
    ops = _ops(Op(op_id="l", type="lowrank_add", targets=["blocks.0.mlp.W_in"],
                  params={"A": T(2, D), "B": T(4 * D, 2)}))  # fmt: skip
    assert torch.allclose(_baked(model, ops), _hooked(model, ops), atol=1e-4)


def test_a_bias_the_model_does_not_have_is_refused():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    sizes = {"hidden_size": D, "intermediate_size": MLP, "vocab_size": 50}
    model = Qwen2ForCausalLM(Qwen2Config(num_hidden_layers=1, num_attention_heads=2,
                                         num_key_value_heads=2, **sizes))  # fmt: skip
    ops = _ops(Op(op_id="b", type="dense_add", targets=["blocks.0.mlp.b_out"],
                  params={"delta": T(D)}))  # fmt: skip
    with pytest.raises(PatchError, match="p:b edits blocks.0.mlp.b_out, which this model"):
        bake(model, ops)


def test_only_ungated_weight_ops_can_bake():
    steer = _steer()
    gated = weight_ops()[0].model_copy(update={"op_id": "g", "gate": "x"})
    check_bakeable(_ops(*weight_ops()))
    with pytest.raises(
        PatchError,
        match=r"hold these ops: p:v, p:g\. Only ungated weight ops export; use load_patched to run",
    ):
        check_bakeable(_ops(weight_ops()[0], steer, gated))


def _base_dir(tmp_path, model, tokenizer=True):
    """Save ``model`` (and a word-level tokenizer) where from_pretrained can read it."""
    path = tmp_path / "base"
    model.save_pretrained(path)
    if tokenizer:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        vocab = {w: i for i, w in enumerate(WORDS)}
        raw = Tokenizer(WordLevel(vocab, unk_token="a"))
        raw.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=raw).save_pretrained(path)
    return path


def _draft(tmp_path, base_dir, ops):
    path = tmp_path / "draft.json"
    path.write_text(Patch(base=f"{base_dir}@main", ops=ops).model_dump_json())
    return path


def _push_to(model, token):
    """A bias on the last MLP's output that makes ``token`` the top next token."""
    direction = model.get_output_embeddings().weight[token].detach()
    delta = put_tensor(1e3 * direction / direction.norm())
    return Op(
        op_id="fix", type="dense_add", targets=["blocks.1.mlp.b_out"], params={"delta": delta}
    )


def test_an_exported_patch_loads_with_from_pretrained_and_gives_the_right_answer(tmp_path, neox):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_dir = _base_dir(tmp_path, neox)
    ids = torch.tensor([AutoTokenizer.from_pretrained(base_dir).encode("a b c d")])
    before = int(neox(input_ids=ids).logits[0, -1].argmax())
    right = (before + 1) % len(WORDS)  # an answer the base model does not give
    draft = _draft(tmp_path, base_dir, [_push_to(neox, right)])
    target = resolve(str(draft), tmp_path / "wiki", str(base_dir))
    out = export(target, tmp_path / "out")
    fixed = AutoModelForCausalLM.from_pretrained(out).eval()
    tokenizer = AutoTokenizer.from_pretrained(out)
    assert (
        int(fixed(input_ids=torch.tensor([tokenizer.encode("a b c d")])).logits[0, -1].argmax())
        == right
    )
    with applied(neox, _ops(_push_to(neox, right))):
        assert torch.allclose(logits(fixed, ids), logits(neox, ids), atol=1e-3)
    record = {"patch": target.patch.id, "base": f"{base_dir}@main"}
    assert (out / PATCH_FILE).read_text() == json.dumps(record, indent=2) + "\n"


def test_export_refuses_a_full_directory_and_a_hook_only_patch_before_it_loads(
    tmp_path, neox, monkeypatch
):
    base_dir = _base_dir(tmp_path, neox, tokenizer=False)
    full = tmp_path / "full"
    full.mkdir()
    (full / "x").write_text("")
    target = resolve(str(_draft(tmp_path, base_dir, weight_ops()[:1])), tmp_path, str(base_dir))
    with pytest.raises(PatchError, match="is not empty"):
        export(target, full)
    monkeypatch.setattr(export_module, "base_model", lambda base: pytest.fail("it loaded"))
    steer = _steer()
    target = resolve(str(_draft(tmp_path, base_dir, [steer])), tmp_path, str(base_dir))
    with pytest.raises(PatchError, match="can't hold"):
        export(target, tmp_path / "new")


def test_load_patched_applies_any_op_with_hooks_for_the_with_block(tmp_path, neox):
    base_dir = _base_dir(tmp_path, neox, tokenizer=False)
    steer = _steer()
    draft = _draft(tmp_path, base_dir, [steer])
    expected = _hooked(neox, _ops(steer))
    with load_patched(str(draft), str(base_dir), tmp_path / "wiki") as model:
        assert torch.allclose(logits(model, IDS), expected, atol=1e-4)
    assert torch.allclose(logits(model, IDS), logits(neox, IDS), atol=1e-4)  # hooks removed


def test_the_export_command_writes_the_model_or_fails_with_the_reason(tmp_path, neox):
    base_dir = _base_dir(tmp_path, neox, tokenizer=False)
    draft = _draft(tmp_path, base_dir, weight_ops()[:1])
    args = ["patch", "export", str(draft), "--model", str(base_dir), "--wiki-dir", str(tmp_path)]
    done = CliRunner().invoke(cli, [*args, "--out", str(tmp_path / "out")])
    assert done.exit_code == 0, done.output
    assert f"→ {tmp_path / 'out'}" in done.output and (tmp_path / "out" / PATCH_FILE).exists()
    again = CliRunner().invoke(cli, [*args, "--out", str(tmp_path / "out")])
    assert again.exit_code == 1 and "is not empty" in again.output


def test_the_base_loads_at_its_revision_in_float32_and_so_does_its_tokenizer(tmp_path, monkeypatch):
    calls = []

    class Fake:
        def __init__(self, name, **kwargs):
            calls.append((name, kwargs))

        @classmethod
        def from_pretrained(cls, name, **kwargs):
            return cls(name, **kwargs)

        def eval(self):
            return self

        def save_pretrained(self, out):
            calls.append(("saved", out))

    monkeypatch.setattr("transformers.AutoModelForCausalLM", Fake)
    monkeypatch.setattr("transformers.AutoTokenizer", Fake)
    assert isinstance(export_module.base_model("org/m@fix@2"), Fake)
    export_module._save_tokenizer("org/m@fix@2", tmp_path)
    assert calls == [("org/m", {"revision": "fix@2", "dtype": torch.float32}),
                     ("org/m", {"revision": "fix@2"}), ("saved", tmp_path)]  # fmt: skip
