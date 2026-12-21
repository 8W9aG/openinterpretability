"""Use a patch outside this project: export the patched weights, or load the model patched.

Two ways to use a fix's patch (issue #13182):

- :func:`export` writes the patched model in the Hugging Face format, so that
  ``AutoModelForCausalLM.from_pretrained(DIR)`` loads the fixed model. Only weight ops can go
  into weights (:func:`bake`). The format has no place for other ops, such as an added
  layer, added neurons, a gate or an activation op. So :func:`export` refuses them.
- :func:`load_patched` loads the base model and applies the patch with hooks, as
  ``--patch`` does. It accepts every op type that :func:`~.apply.applied` accepts, and it
  makes no copy of the weights.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from openinterpretability.patches.apply import _Context
from openinterpretability.patches.deltas import weight_delta
from openinterpretability.patches.history import replay
from openinterpretability.patches.schema import ENCODING, OP_TYPES, Op, PatchError
from openinterpretability.patches.session import Target, patched, resolve

PATCH_FILE = "patch.json"  # what export writes next to the weights: the patch id and base


def check_bakeable(ops: Sequence[tuple[str, Op]]) -> None:
    """Raise :class:`PatchError` unless each op is an ungated weight op, which weights can hold.

    Args:
        ops: Replayed ``(ref, op)`` sequence (:func:`~.history.replay`).

    Raises:
        PatchError: the error names each op that weights can't hold.

    Examples:
        >>> from openinterpretability.patches.schema import Op
        >>> scale = Op(op_id="s", type="scale", targets=["blocks.0.mlp.W_in"],
        ...            params={"factor": 2.0})
        >>> check_bakeable([("p:s", scale)])
        >>> clamp = Op(op_id="c", type="clamp", targets=["blocks.0.mlp.hook_post"],
        ...            params={"index": 3, "value": 1.0})
        >>> check_bakeable([("p:s", scale), ("p:c", clamp)])
        Traceback (most recent call last):
        ...
        openinterpretability.patches.schema.PatchError: weights can't hold these ops: p:c. ...
    """
    refused = [r for r, op in ops if OP_TYPES[op.type].family != "weight" or op.gate is not None]
    if refused:
        raise PatchError(
            f"weights can't hold these ops: {', '.join(refused)}. Only ungated weight ops "
            "export; use load_patched to run the patch with hooks"
        )


@torch.no_grad()
def bake(model: nn.Module, ops: Sequence[tuple[str, Op]], root: Path | None = None) -> None:
    """Write the weight ops of ``ops`` into the parameters of ``model``, at strength 1.

    Each ΔW is calculated from the base weights before any is added. So two ops on one
    parameter give what the hooks of :func:`~.apply.applied` give.

    Args:
        model: Loaded Hugging Face model. Its parameters change in place.
        ops: Replayed ``(ref, op)`` sequence. Each op must be an ungated weight op.
        root: Optional tensor store directory for loading blob references.

    Raises:
        PatchError: an op is not an ungated weight op, its target parameter does not exist, or
            its tensors have the wrong shape or values that are not finite.

    Examples:
        >>> import torch
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> from openinterpretability.patches.schema import Op
        >>> _ = torch.manual_seed(0)
        >>> model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=8, n_head=2, vocab_size=16))
        >>> before = model.transformer.h[0].mlp.c_fc.weight.clone()
        >>> op = Op(op_id="s", type="scale", targets=["blocks.0.mlp.W_in"],
        ...         params={"factor": 2.0})
        >>> bake(model, [("p:s", op)])
        >>> torch.allclose(model.transformer.h[0].mlp.c_fc.weight, 2 * before)
        True
    """
    check_bakeable(ops)
    ctx = _Context(model, {}, 1.0, root)
    deltas = []
    for ref, op in ops:
        (target,) = op.targets
        module, which = ctx.graph.parameter(target)
        if getattr(module, which, None) is None:
            raise PatchError(f"{ref} edits {target}, which this model does not have")
        scale = float(op.params.get("scale", 1.0))
        deltas.append((module, which, scale * weight_delta(ctx, op, target)))
    for module, which, delta in deltas:
        param = getattr(module, which)
        if type(module).__name__ == "Conv1D" and which == "weight":  # GPT-2 stores [in, out]
            delta = delta.t()
        param.add_(delta.to(device=param.device, dtype=param.dtype))


def base_model(base: str) -> nn.Module:
    """Load the model of ``base``, ``<model>@<revision>``, in float32, on the CPU.

    Args:
        base: The patch's base.

    Returns:
        The model, in eval mode.
    """
    from transformers import AutoModelForCausalLM

    name, _, revision = base.partition("@")
    return AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32).eval()


def export(target: Target, out: Path) -> Path:
    """Write the base model of ``target`` with its patch chain baked in, to ``out``.

    It writes the weights and config, the base model's tokenizer, and
    :data:`PATCH_FILE`. ``out`` must be empty or must not exist.

    Args:
        target: The resolved patch (:func:`~.session.resolve`).
        out: The output directory.

    Returns:
        ``out``.

    Raises:
        PatchError: ``out`` holds files, or the patch has an op that weights can't hold.
    """
    if out.exists() and any(out.iterdir()):
        raise PatchError(f"{out} is not empty")
    ops = replay(target.patch.id, target.lookup)
    check_bakeable(ops)  # before the model loads, which can take minutes
    model = base_model(target.patch.base)
    bake(model, ops)
    model.save_pretrained(out)
    _save_tokenizer(target.patch.base, out)
    record = {"patch": target.patch.id, "base": target.patch.base}
    text = json.dumps(record, indent=2) + "\n"
    # Python writes UTF-8 by default on every platform here (PEP 538, 540).
    # A mutant that drops ENCODING changes nothing that a test can see.
    (out / PATCH_FILE).write_text(text, encoding=ENCODING)  # pragma: no mutate, equivalent
    return out


def _save_tokenizer(base: str, out: Path) -> None:
    """Copy the tokenizer of ``base`` to ``out``.

    Args:
        base: The patch's base, ``<model>@<revision>``.
        out: The output directory.
    """
    from transformers import AutoTokenizer

    name, _, revision = base.partition("@")
    AutoTokenizer.from_pretrained(name, revision=revision).save_pretrained(out)


@contextmanager
def load_patched(patch: str, model_name: str, wiki_dir: Path | str = "wiki") -> Iterator[nn.Module]:
    """Load ``model_name`` with ``patch`` applied by hooks, for the ``with`` block.

    Example::

        with load_patched("3fa9c1", "EleutherAI/pythia-70m") as model:
            logits = model(input_ids=ids).logits

    Args:
        patch: A stored patch id, a unique prefix of one, or a draft file.
        model_name: The base model. It must be the model of the patch's base.
        wiki_dir: The wiki that holds the patch store.

    Yields:
        The patched model. The hooks are removed when the ``with`` block ends.
    """
    target = resolve(patch, Path(wiki_dir), model_name)
    model = base_model(target.patch.base)
    with patched(model, target):
        yield model
