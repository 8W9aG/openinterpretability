"""What do Qwen2.5-0.5B's 34 layer-21 VERIFIED poles do at the chat template's tokens? (#15427).

In ``papers/instruct-difference/`` (#6606), layer 21's 34 VERIFIED poles close 86.3% of the
layer's template-token KL gap. Another conversation's activations at the same positions close
86.29%. This script tests whether that effect is a fixed value at fixed positions. It patches
with constants, one template token type at a time, and one pole at a time::

    uv run python scripts/base_instruct_layer21.py --device mps \\
        --out papers/instruct-difference/addendum-layer21.jsonl
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import click
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from base_instruct_measure import (  # noqa: E402
    kl_per_position,
    layer_at_base,
    partner,
    patch_poles,
    rows_per_pass,
    template_positions,
)
from base_instruct_patch import (  # noqa: E402
    BASE,
    CONVERSATIONS,
    INSTRUCT,
    LOGITS_BYTES,
    _hook,
    _load,
    conversation,
    instruct_pass,
    load_prompts,
)

LAYER = 21
SINK_POLE = (567, "negative")  # sequence-initial residual-state pole in wiki/
TOKEN_TYPES = (
    "im_start_pos0",
    "im_start_later",
    "role",
    "newline_after_role",
    "im_end",
    "newline_after_im_end",
)


def verified_layer_poles(wiki_dir: Path, slug: str, layer: int) -> list[tuple[int, str]]:
    """The newest VERIFIED MLP neuron ``(neuron_idx, pole)`` pairs of one layer.

    Matches :func:`base_instruct_patch.verified_by_layer` while scanning only ``L<layer>``.

    Args:
        wiki_dir: The wiki folder.
        slug: Model folder name, such as ``Qwen--Qwen2.5-0.5B``.
        layer: Layer index.

    Returns:
        Sorted unique ``(neuron_idx, pole)`` pairs.
    """
    newest: dict[Path, Path] = {}
    for path in sorted((wiki_dir / "experiments" / slug / f"L{layer}").glob("N*/*.json")):
        newest[path.parent] = path
    out: set[tuple[int, str]] = set()
    for path in newest.values():
        record = json.loads(path.read_text())
        ident = record["submission"]["identifier"]
        if record["verdict"]["status"] == "VERIFIED" and ident.get("kind") == "mlp_neuron_pole":
            out.add((ident["neuron_idx"], ident["pole"]))
    return sorted(out)


def template_token_types(tokens: list[str]) -> dict[str, list[int]]:
    """Partition ``template_positions(tokens)`` into disjoint chat-template token types.

    Args:
        tokens: The conversation's tokens, as the tokenizer spells them.

    Returns:
        Sorted position lists for each key in :data:`TOKEN_TYPES`.

    Examples:
        >>> s, e = "<|im_start|>", "<|im_end|>"
        >>> got = template_token_types([s, "system", "Ċ", "Hi", e, "Ċ", s, "user", "Ċ"])
        >>> got["im_start_pos0"], got["im_start_later"], got["role"], got["im_end"]
        ([0], [6], [1, 7], [4])
    """
    out: dict[str, list[int]] = {k: [] for k in TOKEN_TYPES}
    n = len(tokens)
    for i, piece in enumerate(tokens):
        if piece == "<|im_start|>":
            out["im_start_pos0" if i == 0 else "im_start_later"].append(i)
            if i + 1 < n:
                out["role"].append(i + 1)
            if i + 2 < n:
                out["newline_after_role"].append(i + 2)
        elif piece == "<|im_end|>":
            out["im_end"].append(i)
            if i + 1 < n and tokens[i + 1].startswith("Ċ"):
                out["newline_after_im_end"].append(i + 1)
    return {k: sorted(set(v)) for k, v in out.items()}


def constant_sources(acts: list[torch.Tensor], types_list: list[dict[str, list[int]]]) -> dict:
    """Mean instruct activations over all template positions and over each token type.

    Args:
        acts: Each conversation's layer-21 instruct activations, ``[seq, width]``.
        types_list: Each conversation's :func:`template_token_types`.

    Returns:
        ``template_mean`` (``[width]``) and ``type_means`` (``{type: [width]}``).

    Examples:
        >>> a = [torch.tensor([[1.0, 2.0], [3.0, 4.0]])]
        >>> t = [{"im_start_pos0": [0], "im_start_later": [], "role": [1],
        ...       "newline_after_role": [], "im_end": [], "newline_after_im_end": []}]
        >>> constant_sources(a, t)["template_mean"].tolist()
        [2.0, 3.0]
    """
    by_type: dict[str, list[torch.Tensor]] = {k: [] for k in TOKEN_TYPES}
    all_vecs: list[torch.Tensor] = []
    for act, types in zip(acts, types_list, strict=True):
        for name, pos in types.items():
            if pos:
                chunk = act[pos]
                by_type[name].append(chunk)
                all_vecs.append(chunk)
    width = acts[0].shape[1]
    zeros = torch.zeros(width, dtype=acts[0].dtype)
    type_means = {k: torch.cat(v, dim=0).mean(dim=0) if v else zeros for k, v in by_type.items()}
    return {"template_mean": torch.cat(all_vecs, dim=0).mean(dim=0), "type_means": type_means}


def type_mean_tensor(types: dict[str, list[int]], type_means: dict[str, torch.Tensor], seq: int):
    """Build a ``[seq, width]`` tensor filled with each template token type's mean vector.

    Args:
        types: One conversation's :func:`template_token_types`.
        type_means: Mean vector ``[width]`` per token type.
        seq: Sequence length of the conversation.

    Returns:
        Constant-per-type source tensor ``[seq, width]``.
    """
    sample = next(iter(type_means.values()))
    out = torch.zeros(seq, sample.shape[0], dtype=sample.dtype)
    for name, pos in types.items():
        if pos:
            out[pos] = type_means[name]
    return out


def _slice_positions(acts: list[torch.Tensor], pos_lists: list[list[int]]) -> torch.Tensor:
    """Concatenate activations at ``pos_lists`` across all conversations.

    Args:
        acts: Per-conversation activations ``[seq, width]``.
        pos_lists: Selected token positions per conversation.

    Returns:
        Stacked activation matrix ``[total_positions, width]``.
    """
    return torch.cat([a[pos] for a, pos in zip(acts, pos_lists, strict=True)])


def pole_activation_stats(
    poles: list[tuple[int, str]],
    inst_acts: list[torch.Tensor],
    base_acts: list[torch.Tensor],
    types_list: list[dict[str, list[int]]],
) -> list[dict]:
    """Base vs instruct activation statistics for each pole at position 0 and later template tokens.

    Args:
        poles: The layer's ``(neuron_idx, pole)`` pairs.
        inst_acts: Instruct layer-21 activations per conversation.
        base_acts: Base layer-21 activations per conversation.
        types_list: :func:`template_token_types` per conversation.

    Returns:
        One summary dict per pole with mean, std, and base-to-instruct delta on pos 0 and rest.
    """
    pos0 = [t["im_start_pos0"] for t in types_list]
    rest = [[p for k in TOKEN_TYPES if k != "im_start_pos0" for p in t[k]] for t in types_list]
    p0_inst, p0_base = _slice_positions(inst_acts, pos0), _slice_positions(base_acts, pos0)
    rs_inst, rs_base = _slice_positions(inst_acts, rest), _slice_positions(base_acts, rest)
    rows = []
    for neuron, pole in poles:
        sign = 1.0 if pole == "positive" else -1.0
        # Clamp to the pole's active sign so positive and negative poles measure their own half.
        p0_i = (p0_inst[:, neuron] * sign).clamp(min=0)
        p0_b = (p0_base[:, neuron] * sign).clamp(min=0)
        rs_i = (rs_inst[:, neuron] * sign).clamp(min=0)
        rs_b = (rs_base[:, neuron] * sign).clamp(min=0)
        rows.append(
            {
                "table": "pole_stats",
                "neuron": neuron,
                "pole": pole,
                "pos0_inst_mean": float(p0_i.mean()),
                "pos0_inst_std": float(p0_i.std(unbiased=False)),
                "pos0_base_mean": float(p0_b.mean()),
                "pos0_delta": float(p0_i.mean() - p0_b.mean()),
                "rest_inst_mean": float(rs_i.mean()),
                "rest_base_mean": float(rs_b.mean()),
                "rest_delta": float(rs_i.mean() - rs_b.mean()),
            }
        )
    return rows


def _pass_kl_typed(runner, conv: dict, patches: list) -> list[tuple[float, dict[str, float]]]:
    """Run one batched pass and return overall template KL and per-token-type mean KL.

    Args:
        runner: Model runner executing downstream of layer 21.
        conv: Conversation dict with ``ids``, ``target``, ``read``, and ``types``.
        patches: Intervention functions (one per batch row, or None).

    Returns:
        List of ``(overall_kl, {token_type: mean_kl})`` tuples, one per patch.
    """
    ids, read = conv["ids"], conv["read"]
    batch = ids.repeat(len(patches), 1)
    logits = runner.run_with_interventions(batch, {LAYER: _hook(patches, LAYER)})
    target = conv["target"][read].to(logits.device)
    read_dev = read.to(logits.device)
    pos_to_idx = {int(p): idx for idx, p in enumerate(read.tolist())}
    out = []
    for b in range(len(patches)):
        kl = kl_per_position(target, logits[b, read_dev])
        by_type = {
            name: float(kl[[pos_to_idx[p] for p in pos]].mean())
            for name, pos in conv["types"].items()
            if pos
        }
        out.append((float(kl.mean()), by_type))
    return out


def batched_kl_typed(runner, conv: dict, patches: list) -> list[tuple[float, dict[str, float]]]:
    """Run :func:`_pass_kl_typed` in memory-bounded batches.

    Args:
        runner: Model runner executing downstream of layer 21.
        conv: Conversation dict.
        patches: Intervention functions.

    Returns:
        Per-patch ``(overall_kl, kl_by_type)`` tuples.
    """
    seq, vocab = conv["ids"].shape[1], conv["target"].shape[-1]
    step = rows_per_pass(seq, vocab, LOGITS_BYTES)
    return [row for i in range(0, len(patches), step)
            for row in _pass_kl_typed(runner, conv, patches[i : i + step])]  # fmt: skip


def _instruct_wrap(
    base_act: torch.Tensor,
    all_pos: torch.Tensor,
    chosen: list,
    source: torch.Tensor,
    at: torch.Tensor,
):
    """Put layer 21 at base on all template tokens, then restore ``chosen`` at ``at``.

    Args:
        base_act: Base layer-21 activation ``[seq, width]``.
        all_pos: All template token positions.
        chosen: ``(neuron, pole)`` pairs to restore.
        source: Activation tensor ``[seq, width]`` to copy from.
        at: Token positions where ``chosen`` are restored.

    Returns:
        Intervention callable for layer 21.
    """
    fn = patch_poles(chosen, source, at)
    return lambda act: fn(layer_at_base(act, base_act, all_pos))


def _build_instruct_patches(conv: dict, poles: list[tuple[int, str]], consts: dict) -> dict:
    """Build all ``into_instruct`` layer-21 interventions for one conversation.

    Args:
        conv: Conversation dict with ``inst``, ``base_acts``, ``other``, ``read``, ``types``.
        poles: The layer-21 VERIFIED ``(neuron, pole)`` pairs.
        consts: Output of :func:`constant_sources`.

    Returns:
        Ordered mapping of condition name to intervention function.
    """
    inst, base_act, other = conv["inst"], conv["base_acts"], conv["other"]
    all_pos, types, seq = conv["read"], conv["types"], inst.shape[0]
    # Constant sources test whether a fixed value reproduces the prompt-independent share.
    const_all = consts["template_mean"].unsqueeze(0).expand(seq, -1)
    const_typed = type_mean_tensor(types, consts["type_means"], seq)
    const_pos0 = consts["type_means"]["im_start_pos0"].unsqueeze(0).expand(seq, -1)
    pos0 = torch.tensor(types["im_start_pos0"], dtype=torch.long)
    im_start_all = torch.tensor(
        sorted(types["im_start_pos0"] + types["im_start_later"]), dtype=torch.long
    )
    except_pos0 = torch.tensor([p for p in all_pos.tolist() if p != 0], dtype=torch.long)

    wrap = functools.partial(_instruct_wrap, base_act, all_pos)

    patches: dict = {
        "base": wrap([], inst, all_pos),
        "verified": wrap(poles, inst, all_pos),
        "other": wrap(poles, other, all_pos),
        "const_template_mean": wrap(poles, const_all, all_pos),
        "const_type_mean": wrap(poles, const_typed, all_pos),
        "const_pos0": wrap(poles, const_pos0, pos0),
        "type_im_start_all": wrap(poles, inst, im_start_all),
        "type_all_except_pos0": wrap(poles, inst, except_pos0),
    }
    for name in TOKEN_TYPES:
        patches[f"type_{name}"] = wrap(poles, inst, torch.tensor(types[name], dtype=torch.long))
    for neuron, pole in poles:
        patches[f"pole_N{neuron}_{pole}"] = wrap([(neuron, pole)], inst, all_pos)
    if SINK_POLE in poles:
        rest = [p for p in poles if p != SINK_POLE]
        patches["sink_only_pos0"] = wrap([SINK_POLE], inst, pos0)
        patches["sink_const_pos0"] = wrap([SINK_POLE], const_pos0, pos0)
        patches["without_sink"] = wrap(rest, inst, all_pos)
        patches["without_sink_pos0"] = wrap(rest, inst, pos0)
    return patches


def _build_base_patches(conv: dict, poles: list[tuple[int, str]], consts: dict) -> dict:
    """Build key ``into_base`` layer-21 interventions for one conversation.

    Args:
        conv: Conversation dict with ``inst``, ``other``, ``read``, ``types``.
        poles: The layer-21 VERIFIED ``(neuron, pole)`` pairs.
        consts: Output of :func:`constant_sources`.

    Returns:
        Ordered mapping of condition name to intervention function (or None for ``none``).
    """
    inst, other, all_pos, types = conv["inst"], conv["other"], conv["read"], conv["types"]
    pos0 = torch.tensor(types["im_start_pos0"], dtype=torch.long)
    const_all = consts["template_mean"].unsqueeze(0).expand(inst.shape[0], -1)
    patches: dict = {
        "none": None,
        "verified": patch_poles(poles, inst, all_pos),
        "other": patch_poles(poles, other, all_pos),
        "const_template_mean": patch_poles(poles, const_all, all_pos),
        "type_im_start_pos0": patch_poles(poles, inst, pos0),
    }
    if SINK_POLE in poles:
        rest = [p for p in poles if p != SINK_POLE]
        patches["sink_only"] = patch_poles([SINK_POLE], inst, all_pos)
        patches["sink_only_pos0"] = patch_poles([SINK_POLE], inst, pos0)
        patches["without_sink"] = patch_poles(rest, inst, all_pos)
    return patches


def _kl_rows(design: str, conv_idx: int, names: list[str], results: list) -> list[dict]:
    """Format ``(kl, kl_by_type)`` tuples as JSONL rows.

    Args:
        design: ``into_instruct`` or ``into_base``.
        conv_idx: Conversation index.
        names: Condition names in the same order as ``results``.
        results: Output of :func:`batched_kl_typed`.

    Returns:
        List of JSON-serialisable dicts.
    """
    return [
        {
            "table": "kl",
            "design": design,
            "layer": LAYER,
            "conversation": conv_idx,
            "condition": name,
            "kl": kl,
            "kl_by_type": by_type,
        }
        for name, (kl, by_type) in zip(names, results, strict=True)
    ]


def _eval_design(
    design: str, runner, convs: list, state: dict, poles: list, consts: dict
) -> list[dict]:  # pragma: no cover - runs model
    """Evaluate all conditions of ``design`` across ``convs``.

    Args:
        design: ``into_base`` or ``into_instruct``.
        runner: Model runner for ``design``.
        convs: Conversation ``(ids, start)`` tuples.
        state: Cached ``targets``, ``inst_acts``, ``base_acts``, ``reads_pos``, ``types_list``.
        poles: Layer-21 VERIFIED poles.
        consts: Output of :func:`constant_sources`.

    Returns:
        JSONL KL rows for ``design``.
    """
    builder = _build_base_patches if design == "into_base" else _build_instruct_patches
    lengths = [ids.shape[1] for ids, _ in convs]
    rows: list[dict] = []
    for i, (ids, _) in enumerate(convs):
        other = state["inst_acts"][partner(lengths, i)][: ids.shape[1]]
        conv = {
            "ids": ids,
            "target": state["targets"][i],
            "inst": state["inst_acts"][i],
            "base_acts": state["base_acts"][i],
            "other": other,
            "read": state["reads_pos"][i],
            "types": state["types_list"][i],
        }
        patches = builder(conv, poles, consts)
        found = batched_kl_typed(runner, conv, list(patches.values()))
        rows += _kl_rows(design, i, list(patches), found)
        click.echo(f"{design} {i + 1}/{len(convs)}", err=True)
    return rows


@click.command()
@click.option("--wiki-dir", type=click.Path(file_okay=False, path_type=Path), default=Path("wiki"))
@click.option("--base", "base_name", default=BASE, show_default=True)
@click.option("--instruct", "instruct_name", default=INSTRUCT, show_default=True)
@click.option("--device", default="auto", show_default=True)
@click.option("--conversations", default=CONVERSATIONS, show_default=True)
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(wiki_dir, base_name, instruct_name, device, conversations, out):  # pragma: no cover
    """Run the layer-21 template-position diagnostic suite on Qwen2.5-0.5B (#15427).

    Args:
        wiki_dir: The wiki folder.
        base_name: The base model.
        instruct_name: Its instruct model.
        device: Torch device, such as ``mps``, ``cuda``, or ``auto``.
        conversations: Number of UltraChat conversations.
        out: Output JSONL path.
    """
    poles = verified_layer_poles(wiki_dir, base_name.replace("/", "--"), LAYER)
    instruct = _load(instruct_name, device)
    convs = [conversation(instruct, user) for user in load_prompts(conversations)]
    tok = instruct.tokenizer
    tok_lists = [tok.convert_ids_to_tokens(ids[0].tolist()) for ids, _ in convs]
    types_list = [template_token_types(t) for t in tok_lists]
    reads_pos = [torch.tensor(template_positions(t), dtype=torch.long) for t in tok_lists]
    inst_reads = [instruct_pass(instruct, ids, [LAYER]) for ids, _ in convs]
    targets, inst_acts = [r[0] for r in inst_reads], [r[1][LAYER] for r in inst_reads]
    consts = constant_sources(inst_acts, types_list)
    # Release each float32 model before loading the other so MPS memory stays bounded.
    del instruct
    base = _load(base_name, device)
    base_acts = [instruct_pass(base, ids, [LAYER])[1][LAYER] for ids, _ in convs]
    state = {
        "targets": targets,
        "inst_acts": inst_acts,
        "base_acts": base_acts,
        "reads_pos": reads_pos,
        "types_list": types_list,
    }
    rows: list[dict] = [
        {
            "table": "setup",
            "base": base_name,
            "instruct": instruct_name,
            "layer": LAYER,
            "conversations": len(convs),
            "poles": [[n, p] for n, p in poles],
        },
        *pole_activation_stats(poles, inst_acts, base_acts, types_list),
        *_eval_design("into_base", base, convs, state, poles, consts),
    ]
    del base
    rows += _eval_design("into_instruct", _load(instruct_name, device), convs, state, poles, consts)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    click.echo(f"wrote {len(rows)} rows → {out}")


if __name__ == "__main__":  # pragma: no cover
    main()
